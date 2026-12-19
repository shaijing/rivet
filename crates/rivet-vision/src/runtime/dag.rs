//! Bounded batch-morsel scheduling for executable DAGs. Nodes run in dependency
//! order within each morsel; independent morsels execute on persistent workers.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rivet_data::sampler::IndexSampler;

use crate::runtime::memory::{ManagedMemoryBudget, MemoryReservation};
use crate::runtime::schedule::{ExecutableGraph, GraphScratch, Morsel};
use crate::runtime::{RuntimeResult, WorkItem, WorkerPool, runtime_error};

#[cfg(test)]
use crate::runtime::memory::ManagedMemorySnapshot;
/// Per-morsel managed footprint, including allocation while the morsel runs.
#[derive(Clone, Debug)]
pub struct DagMemoryAdmission {
    pub budget: ManagedMemoryBudget,
    pub bytes_per_morsel: usize,
}

struct PreparedMorsel {
    value: Morsel,
    managed_bytes: Option<usize>,
    error: Option<super::RuntimeError>,
}

type Preflight = Box<dyn Fn(&mut Morsel) -> RuntimeResult<Option<usize>> + Send + Sync>;

struct AdmittedMorsel {
    value: Morsel,
    reservation: Option<MemoryReservation>,
    error: Option<super::RuntimeError>,
}

pub struct DagPipelineExecutor {
    graph: Arc<ExecutableGraph>,
    workers: Option<WorkerPool<AdmittedMorsel, AdmittedMorsel, super::RuntimeError>>,
    inline_scratch: Option<GraphScratch>,
    ready: BTreeMap<u64, AdmittedMorsel>,
    admission: Option<DagMemoryAdmission>,
    preflight: Option<(usize, Preflight)>,
    pending: Option<PreparedMorsel>,
    batch_size: usize,
    drop_last: bool,
    capacity: usize,
    memory_limits: crate::runtime::memory::GraphMemoryLimits,
    submitted: u64,
    delivered: u64,
    exhausted: bool,
    cancelled: Arc<AtomicBool>,
}
impl DagPipelineExecutor {
    /// Observed-live limits apply independently to each graph invocation;
    /// reorder buffers, other workers and caller outputs are outside this scope.
    pub fn with_memory_limits(
        graph: Arc<ExecutableGraph>,
        batch_size: usize,
        drop_last: bool,
        num_workers: usize,
        prefetch_batches: usize,
        memory_limits: crate::runtime::memory::GraphMemoryLimits,
    ) -> RuntimeResult<Self> {
        Self::with_managed_admission(
            graph,
            batch_size,
            drop_last,
            num_workers,
            prefetch_batches,
            memory_limits,
            None,
        )
    }

    /// Admit whole morsels in sequence order using the declared footprint.
    /// The declaration covers managed allocation only. Callers must separately
    /// document allocations that their kernels cannot bound.
    pub fn with_managed_admission(
        graph: Arc<ExecutableGraph>,
        batch_size: usize,
        drop_last: bool,
        num_workers: usize,
        prefetch_batches: usize,
        memory_limits: crate::runtime::memory::GraphMemoryLimits,
        admission: Option<DagMemoryAdmission>,
    ) -> RuntimeResult<Self> {
        if batch_size == 0 || memory_limits.max_value_logical_bytes == 0 {
            return Err(runtime_error(
                "DAG batch size and single-value logical byte limit must be positive",
            ));
        }
        let capacity = prefetch_batches
            .checked_add(1)
            .ok_or_else(|| runtime_error("DAG prefetch capacity overflow"))?;
        let cancelled = Arc::new(AtomicBool::new(false));
        let workers = if num_workers == 0 {
            None
        } else {
            let graph = Arc::clone(&graph);
            let cancelled = Arc::clone(&cancelled);
            Some(WorkerPool::with_worker(
                num_workers,
                capacity,
                move || {
                    let graph = Arc::clone(&graph);
                    let mut scratch = graph.scratch();
                    let cancelled = Arc::clone(&cancelled);
                    move |mut input: AdmittedMorsel, _| {
                        if let Some(error) = input.error {
                            return Err(error);
                        }
                        let value = graph
                            .execute_reusing_with_budget(
                                input.value,
                                memory_limits,
                                &mut scratch,
                                input.reservation.as_mut(),
                                Some(&cancelled),
                            )
                            .map_err(|error| runtime_error(error.to_string()))?;
                        Ok(AdmittedMorsel {
                            value,
                            reservation: input.reservation,
                            error: None,
                        })
                    }
                },
                |worker, index| {
                    runtime_error(format!(
                        "DAG worker {worker} panicked at source index {index}"
                    ))
                },
            )?)
        };
        let inline_scratch = (num_workers == 0).then(|| graph.scratch());
        Ok(Self {
            graph,
            workers,
            inline_scratch,
            admission,
            preflight: None,
            pending: None,
            ready: BTreeMap::new(),
            batch_size,
            drop_last,
            capacity,
            memory_limits,
            submitted: 0,
            delivered: 0,
            exhausted: false,
            cancelled,
        })
    }
    /// Prepare at most one batch ahead of managed admission. The callback
    /// stores the encoded payload and its logical byte count in the morsel.
    /// Return a proven managed-byte upper bound when available. Unknown
    /// bounds use the configured per-morsel reservation.
    pub fn with_preflight(
        mut self,
        max_encoded_bytes: usize,
        prepare: impl Fn(&mut Morsel) -> RuntimeResult<Option<usize>> + Send + Sync + 'static,
    ) -> Self {
        self.preflight = Some((max_encoded_bytes, Box::new(prepare)));
        self
    }

    pub fn memory_limits(&self) -> crate::runtime::memory::GraphMemoryLimits {
        self.memory_limits
    }
    #[cfg(test)]
    pub(crate) fn managed_memory_snapshot(&self) -> Option<ManagedMemorySnapshot> {
        self.admission
            .as_ref()
            .map(|admission| admission.budget.snapshot())
    }

    pub fn next_morsel(&mut self, sampler: &mut IndexSampler) -> RuntimeResult<Option<Morsel>> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let result = self.next_inner(sampler);
        if result.is_err() {
            self.cancel();
        }
        result
    }
    /// Stop requesting source data and discard undelivered work. Active
    /// workers stop at the next node boundary before their reservations drop.
    pub fn cancel(&mut self) {
        self.cancelled.store(true, Ordering::Release);

        self.pending.take();
        self.ready.clear();
        self.workers.take();
        self.inline_scratch.take();
    }

    fn deliver(&mut self, output: AdmittedMorsel) -> Morsel {
        self.delivered += 1;
        drop(output.reservation);
        output.value
    }

    fn next_inner(&mut self, sampler: &mut IndexSampler) -> RuntimeResult<Option<Morsel>> {
        if self.workers.is_none() {
            if self.exhausted {
                return Ok(None);
            }
            let Some(AdmittedMorsel {
                value: input,
                mut reservation,
                error,
            }) = self.admit_next(sampler)?
            else {
                if self.pending.is_some() {
                    return Err(runtime_error(
                        "managed memory capacity is held by another executor",
                    ));
                }
                self.inline_scratch.take();
                return Ok(None);
            };
            if let Some(error) = error {
                return Err(error);
            }
            let output = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.graph.execute_reusing_with_budget(
                    input,
                    self.memory_limits,
                    self.inline_scratch.as_mut().expect("inline graph"),
                    reservation.as_mut(),
                    None,
                )
            }))
            .map_err(|_| runtime_error("DAG inline operator panicked"))?
            .map_err(|error| runtime_error(error.to_string()))?;
            drop(reservation);
            self.delivered += 1;
            return Ok(Some(output));
        }
        while !self.exhausted && self.submitted - self.delivered < self.capacity as u64 {
            let Some(input) = self.admit_next(sampler)? else {
                break;
            };
            self.workers
                .as_ref()
                .expect("worker path")
                .submit(WorkItem {
                    batch_id: input.value.sequence_id,
                    position: 0,
                    sample_index: input.value.source_indices.first().copied().unwrap_or(0),
                    payload: input,
                })?;
        }
        if self.delivered == self.submitted {
            return if !self.exhausted && self.admission.is_some() {
                Err(runtime_error(
                    "managed memory capacity is held by another executor",
                ))
            } else {
                self.workers.take();
                Ok(None)
            };
        }
        loop {
            if let Some(output) = self.ready.remove(&self.delivered) {
                return Ok(Some(self.deliver(output)));
            }
            let workers = self.workers.as_ref().expect("worker path");
            let result = workers.recv();
            let result = result?;
            let output = result.result?;
            if result.batch_id == self.delivered {
                return Ok(Some(self.deliver(output)));
            }
            self.ready.insert(result.batch_id, output);
        }
    }
    // Outer None asks the coordinator to drain existing work. Inner None
    // represents unbudgeted execution.
    fn reserve_morsel(
        &self,
        managed_bytes: Option<usize>,
    ) -> RuntimeResult<Option<Option<MemoryReservation>>> {
        let Some(admission) = &self.admission else {
            return Ok(Some(None));
        };
        admission
            .budget
            .try_reserve(
                managed_bytes
                    .map(|bytes| bytes.min(admission.budget.limit_bytes()))
                    .unwrap_or(admission.bytes_per_morsel),
            )
            .map(|result| result.map(Some))
            .map_err(|error| runtime_error(error.to_string()))
    }

    fn admit_next(&mut self, sampler: &mut IndexSampler) -> RuntimeResult<Option<AdmittedMorsel>> {
        if self.pending.is_none() {
            let Some(mut value) = self.sample(sampler) else {
                return Ok(None);
            };
            let (managed_bytes, error) = if let Some((limit, prepare)) = &self.preflight {
                let bound =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(&mut value)))
                        .unwrap_or_else(|_| {
                            Err(runtime_error(format!(
                                "DAG source preflight panicked at source index {}",
                                value.source_indices.first().copied().unwrap_or(0),
                            )))
                        });
                if value.bytes > *limit {
                    return Err(runtime_error(format!(
                        "morsel {} requires {} pending encoded bytes, above the limit of {limit}",
                        value.sequence_id, value.bytes,
                    )));
                }
                match bound {
                    Ok(bytes) => (bytes, None),
                    Err(error) => {
                        // This sequence will fail through the normal result
                        // channel. Its successors no longer need source reads.
                        self.exhausted = true;
                        (None, Some(error))
                    }
                }
            } else {
                (None, None)
            };
            self.pending = Some(PreparedMorsel {
                value,
                managed_bytes,
                error,
            });
        }
        let prepared = self.pending.as_ref().expect("prepared morsel");
        let reservation = if prepared.error.is_some() {
            None
        } else {
            let Some(reservation) = self.reserve_morsel(prepared.managed_bytes)? else {
                return Ok(None);
            };
            reservation
        };
        let prepared = self.pending.take().expect("prepared morsel");
        self.submitted += 1;
        Ok(Some(AdmittedMorsel {
            value: prepared.value,
            reservation,
            error: prepared.error,
        }))
    }

    fn sample(&mut self, sampler: &mut IndexSampler) -> Option<Morsel> {
        let Some(indices) = sampler.next_indices(self.batch_size) else {
            self.exhausted = true;
            return None;
        };
        if self.drop_last && indices.len() < self.batch_size {
            self.exhausted = true;
            return None;
        }
        Some(Morsel::new(self.submitted, indices))
    }
}

impl Drop for DagPipelineExecutor {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(test)]
mod tests {
    use rivet_data::sampler::SamplerPlan;

    use crate::runtime::dag::*;
    use crate::runtime::schedule::{
        ExecutionLane, PhysicalNodeKind, PhysicalNodeSpec, PhysicalOperator,
    };

    struct Read {
        panic_at: Option<usize>,
    }
    impl PhysicalOperator for Read {
        fn name(&self) -> &str {
            "Read"
        }
        fn execute(&self, mut input: Morsel) -> RuntimeResult<Morsel> {
            if self
                .panic_at
                .is_some_and(|index| input.source_indices.contains(&index))
            {
                panic!("read failure");
            }
            if input.sequence_id == 0 {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            input.bytes = input.source_indices.len() * 16;
            Ok(input)
        }
    }
    fn executor(
        workers: usize,
        drop_last: bool,
        max_bytes: usize,
        panic_at: Option<usize>,
    ) -> DagPipelineExecutor {
        let mut graph = ExecutableGraph::new();
        let root = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Io)
                .with_operator(Arc::new(Read { panic_at })),
            [],
        );
        graph.set_root(root).unwrap();
        DagPipelineExecutor::with_memory_limits(
            Arc::new(graph.prepare().unwrap()),
            2,
            drop_last,
            workers,
            2,
            crate::runtime::memory::GraphMemoryLimits {
                max_value_logical_bytes: max_bytes,
                ..Default::default()
            },
        )
        .unwrap()
    }
    #[test]
    fn morsel_workers_preserve_order_and_drop_last() {
        for workers in [0, 3] {
            for drop_last in [false, true] {
                let mut executor = executor(workers, drop_last, 128, None);
                let mut sampler =
                    IndexSampler::new(SamplerPlan::Sequential { start: 0, end: 5 }, 0);
                let mut indices = Vec::new();
                while let Some(output) = executor.next_morsel(&mut sampler).unwrap() {
                    assert_eq!(output.sequence_id as usize, indices.len());
                    indices.push(output.source_indices);
                }
                assert_eq!(
                    indices,
                    if drop_last {
                        vec![vec![0, 1], vec![2, 3]]
                    } else {
                        vec![vec![0, 1], vec![2, 3], vec![4]]
                    }
                );
            }
        }
    }
    #[test]
    fn bounded_tensor_results_keep_reservations_while_reordered() {
        use std::sync::{Mutex, mpsc};
        use std::time::Duration;

        use crate::runtime::schedule::ExecutionValue;

        struct GateFirst(Mutex<mpsc::Receiver<()>>);
        impl PhysicalOperator for GateFirst {
            fn name(&self) -> &str {
                "GateFirst"
            }
            fn managed_output_bytes(&self, _: &[Morsel]) -> RuntimeResult<Option<usize>> {
                Ok(Some(8))
            }
            fn execute(&self, mut morsel: Morsel) -> RuntimeResult<Morsel> {
                if morsel.sequence_id == 0 {
                    self.0
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap();
                }
                let value = rivet_core::Tensor::from_slice(
                    &[morsel.sequence_id as u8; 8],
                    [8],
                    &rivet_core::Device::Cpu,
                )
                .unwrap();
                morsel.values.push(ExecutionValue::Tensor(value));
                morsel.bytes = 8;
                Ok(morsel)
            }
        }

        let (release, gate) = mpsc::channel();
        let mut graph = ExecutableGraph::new();
        let root = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Io)
                .with_operator(Arc::new(GateFirst(Mutex::new(gate)))),
            [],
        );
        graph.set_root(root).unwrap();
        let budget = ManagedMemoryBudget::new(16);
        let mut executor = DagPipelineExecutor::with_managed_admission(
            Arc::new(graph.prepare().unwrap()),
            2,
            false,
            2,
            6,
            Default::default(),
            Some(DagMemoryAdmission {
                budget: budget.clone(),
                bytes_per_morsel: 8,
            }),
        )
        .unwrap();
        let handle = std::thread::spawn(move || {
            let mut sampler = IndexSampler::new(SamplerPlan::Sequential { start: 0, end: 4 }, 0);
            let first = executor.next_morsel(&mut sampler).unwrap().unwrap();
            (executor, sampler, first)
        });

        use std::time::Instant;
        let deadline = Instant::now() + Duration::from_secs(2);
        while budget.snapshot().reserved_bytes < 16 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        let held = budget.snapshot().reserved_bytes;
        release.send(()).unwrap();
        let (mut executor, mut sampler, first) = handle.join().unwrap();
        assert_eq!(held, 16);
        assert_eq!(first.sequence_id, 0);
        assert_eq!(budget.snapshot().reserved_bytes, 8);
        let second = executor.next_morsel(&mut sampler).unwrap().unwrap();
        assert_eq!(second.sequence_id, 1);
        assert_eq!(budget.snapshot().reserved_bytes, 0);
        assert_eq!(budget.snapshot().peak_reserved_bytes, 16);
        assert!(executor.next_morsel(&mut sampler).unwrap().is_none());
    }

    #[test]
    fn managed_admission_throttles_reorder_and_releases_on_error_or_drop() {
        for (limit, panic_at, take) in [
            (64, None, 6),
            (64, None, 1),
            (64, Some(2), 6),
            (16, None, 6),
        ] {
            let graph = executor(0, false, 128, panic_at).graph.clone();
            let budget = ManagedMemoryBudget::new(limit);
            let mut executor = DagPipelineExecutor::with_managed_admission(
                graph,
                2,
                false,
                4,
                6,
                Default::default(),
                Some(DagMemoryAdmission {
                    budget: budget.clone(),
                    bytes_per_morsel: 32,
                }),
            )
            .unwrap();
            let mut sampler = IndexSampler::new(SamplerPlan::Sequential { start: 0, end: 12 }, 0);
            let mut failed = false;
            for sequence in 0..take {
                match executor.next_morsel(&mut sampler) {
                    Ok(Some(output)) => assert_eq!(output.sequence_id, sequence),
                    other => {
                        assert!(other.is_err());
                        failed = true;
                        break;
                    }
                }
                // A slow consumer leaves at most one later result reserved.
                assert!(budget.snapshot().reserved_bytes <= 32);
            }
            assert_eq!(failed, panic_at.is_some() || limit < 32);
            drop(executor);
            let memory = budget.snapshot();
            assert_eq!(memory.reserved_bytes, 0);
            assert_eq!(memory.peak_reserved_bytes, if limit < 32 { 0 } else { 64 });
        }
    }

    #[test]
    fn byte_limit_and_panics_make_morsel_execution_terminal() {
        for workers in [0, 2] {
            for (limit, panic_at) in [(8, None), (128, Some(0))] {
                let mut executor = executor(workers, false, limit, panic_at);
                let mut sampler =
                    IndexSampler::new(SamplerPlan::Sequential { start: 0, end: 20 }, 0);
                assert!(executor.next_morsel(&mut sampler).is_err());
                assert!(executor.next_morsel(&mut sampler).unwrap().is_none());
            }
        }
    }
    #[test]
    fn observed_limit_is_per_invocation_and_unknown_values_fail_terminally() {
        for workers in [0, 2] {
            let original = executor(workers, false, 128, None);
            let limits = crate::runtime::memory::GraphMemoryLimits {
                max_value_logical_bytes: 128,
                max_observed_live_backing_bytes: Some(1024),
            };
            let mut executor = DagPipelineExecutor::with_memory_limits(
                Arc::clone(&original.graph),
                2,
                false,
                workers,
                2,
                limits,
            )
            .unwrap();
            assert_eq!(executor.memory_limits(), limits);

            let mut sampler = IndexSampler::new(SamplerPlan::Sequential { start: 0, end: 5 }, 0);
            assert!(
                executor
                    .next_morsel(&mut sampler)
                    .unwrap_err()
                    .to_string()
                    .contains("unknown backing capacity")
            );
            assert!(executor.next_morsel(&mut sampler).unwrap().is_none());
        }
    }
}
