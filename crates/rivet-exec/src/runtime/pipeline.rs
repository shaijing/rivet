use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Instant;

use rivet_data::sampler::IndexSampler;

use crate::physical::{
    ExecutableGraph, ExecutionLane, KernelStage, PhysNodeId, PhysicalNodeKind, PhysicalNodeSpec,
    PhysicalProfiler, TransferKind,
};

use super::reorder::PrefetchCoordinator;
use super::stages::{PersistentStageGraph, StageNodes};
use super::{RuntimeError, RuntimeResult, StageQueueLimits, WorkerPool, runtime_error};

/// Domain callbacks used by the physical pipeline executor. The executor owns
/// sampling order, source-to-worker dispatch, prefetch, result ordering, and
/// terminal failure state. The adapter owns only domain values and kernels.
pub trait PhysicalPipelineAdapter: Send + Sync + 'static {
    type Sample: Send + 'static;
    type Output: Send + 'static;
    type Batch: Send + 'static;
    type BatchBuilder;
    type Error: Send + 'static;

    fn batch_size(&self) -> usize;
    fn drop_last(&self) -> bool;
    fn is_batch_native(&self) -> bool;
    /// Preferred maximum samples per worker work item for adapters with a
    /// known lightweight sample path. `None` uses the runtime heuristic.
    fn worker_chunk_size_hint(&self) -> Option<usize> {
        None
    }
    fn fetch_samples(&self, indices: &[usize]) -> Result<Vec<Self::Sample>, Self::Error>;
    /// Decode or normalize source representation before CPU semantic ops.
    /// The default is identity for adapters whose source is already decoded.
    fn decode_sample(
        &self,
        sample: Self::Sample,
        _sample_index: usize,
    ) -> Result<Self::Sample, Self::Error> {
        Ok(sample)
    }
    fn process_sample(
        &self,
        sample: Self::Sample,
        sample_index: usize,
    ) -> Result<Self::Output, Self::Error>;
    fn worker_panic_error(&self, worker_id: usize, sample_index: usize) -> Self::Error;

    /// Legacy reported logical payload weight. Default zero means unreported,
    /// not proof of a zero-byte allocation. These weights feed queue counters.
    fn sample_bytes(&self, _sample: &Self::Sample) -> usize {
        0
    }

    /// Reported logical payload weight; default zero is unreported.
    fn output_bytes(&self, _output: &Self::Output) -> usize {
        0
    }

    /// Reported logical payload weight; default zero is unreported.
    fn batch_bytes(&self, _batch: &Self::Batch) -> usize {
        0
    }

    /// Batch-native sources can bypass per-sample materialization and the
    /// sample kernel stage. Return `None` only when `is_batch_native()` is
    /// false.
    fn fetch_batch(&self, _indices: &[usize]) -> Result<Option<Self::Batch>, Self::Error> {
        Ok(None)
    }

    fn batch_builder(&self, capacity: usize) -> Self::BatchBuilder;
    fn push_batch_sample(
        &self,
        builder: &mut Self::BatchBuilder,
        sample: Self::Output,
    ) -> Result<(), Self::Error>;
    fn finish_batch(&self, builder: Self::BatchBuilder) -> Result<Self::Batch, Self::Error>;
    fn apply_batch(&self, batch: Self::Batch) -> Result<Self::Batch, Self::Error>;

    /// Execute a batch operation with the logical source indices that formed
    /// this batch. Stochastic batch-native adapters use these indices to keep
    /// augmentation parameters independent of worker scheduling and batching.
    fn apply_batch_with_indices(
        &self,
        batch: Self::Batch,
        _indices: &[usize],
    ) -> Result<Self::Batch, Self::Error> {
        self.apply_batch(batch)
    }

    /// Execute one explicitly planned residency transition. Adapters that do
    /// not support transfer nodes fail closed instead of hiding a copy in a
    /// kernel or sink callback.
    fn transfer_batch(
        &self,
        _batch: Self::Batch,
        _kind: TransferKind,
        _target: ExecutionLane,
    ) -> Result<Self::Batch, PipelineError<Self::Error>> {
        Err(PipelineError::Runtime(runtime_error(
            "physical graph contains a transfer node unsupported by this adapter",
        )))
    }

    /// Execute a batch-stage kernel placed on a device lane after any explicit
    /// transfer node. The default fails closed for adapters without device
    /// kernels.
    fn apply_device_batch(
        &self,
        _batch: Self::Batch,
        _target: ExecutionLane,
    ) -> Result<Self::Batch, PipelineError<Self::Error>> {
        Err(PipelineError::Runtime(runtime_error(
            "physical graph contains a device batch kernel unsupported by this adapter",
        )))
    }

    /// Device-kernel counterpart of [`Self::apply_batch_with_indices`].
    fn apply_device_batch_with_indices(
        &self,
        batch: Self::Batch,
        target: ExecutionLane,
        _indices: &[usize],
    ) -> Result<Self::Batch, PipelineError<Self::Error>> {
        self.apply_device_batch(batch, target)
    }
}

#[derive(Debug)]
pub enum PipelineError<E> {
    Runtime(RuntimeError),
    Domain(E),
}

impl<E: fmt::Display> fmt::Display for PipelineError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(error) => error.fmt(f),
            Self::Domain(error) => error.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for PipelineError<E> {}

/// Persistent physical pipeline runtime used by domain adapters such as vision.
/// Stage queues bound retained work, while sequence ids preserve sampler order.
pub struct PhysicalPipelineExecutor<P: PhysicalPipelineAdapter> {
    adapter: Arc<P>,
    max_in_flight_batches: usize,
    explanation: crate::physical::PhysicalExplanation,
    sampler_node: Option<PhysNodeId>,
    stages: Option<PersistentStageGraph<P>>,
    cpu_only: Option<CpuOnlyPipeline<P>>,
    stage_queue_limits: StageQueueLimits,
    profiler: PhysicalProfiler,
    num_workers: usize,
    next_sequence_id: u64,
    next_output_sequence_id: u64,
    in_flight_batches: usize,
    source_exhausted: bool,
    failed: bool,
}

struct CpuOnlyPipeline<P: PhysicalPipelineAdapter> {
    nodes: StageNodes,
    chunk_size: usize,
    workers: Option<WorkerPool<Vec<(usize, P::Sample)>, Vec<P::Output>, P::Error>>,
    pending: PrefetchCoordinator<P::Output>,
}

impl<P: PhysicalPipelineAdapter> PhysicalPipelineExecutor<P> {
    pub fn new(
        adapter: Arc<P>,
        num_workers: usize,
        prefetch_batches: usize,
    ) -> RuntimeResult<Self> {
        let graph = default_graph(adapter.is_batch_native()).map_err(graph_runtime_error)?;
        Self::with_graph(adapter, num_workers, prefetch_batches, graph)
    }

    /// Create a runtime from a linear schedule.
    pub fn with_graph(
        adapter: Arc<P>,
        num_workers: usize,
        prefetch_batches: usize,
        graph: ExecutableGraph<()>,
    ) -> RuntimeResult<Self> {
        Self::with_graph_limits(
            adapter,
            num_workers,
            prefetch_batches,
            512 * 1024 * 1024,
            graph,
        )
    }

    pub fn with_graph_limits(
        adapter: Arc<P>,
        num_workers: usize,
        prefetch_batches: usize,
        stage_queue_max_bytes: usize,
        graph: ExecutableGraph<()>,
    ) -> RuntimeResult<Self> {
        Self::with_graph_limits_and_profiling(
            adapter,
            num_workers,
            prefetch_batches,
            stage_queue_max_bytes,
            graph,
            false,
        )
    }

    pub fn with_graph_limits_and_profiling(
        adapter: Arc<P>,
        num_workers: usize,
        prefetch_batches: usize,
        stage_queue_max_bytes: usize,
        mut graph: ExecutableGraph<()>,
        profiling_enabled: bool,
    ) -> RuntimeResult<Self> {
        let order = graph.validate_order().map_err(graph_runtime_error)?;
        Self::from_stages(
            adapter,
            num_workers,
            prefetch_batches,
            stage_queue_max_bytes,
            &graph,
            order,
            profiling_enabled,
        )
    }

    /// Bind a typed adapter to the same prepared stages used by DAG execution.
    pub fn from_schedule(
        adapter: Arc<P>,
        num_workers: usize,
        prefetch_batches: usize,
        stage_queue_max_bytes: usize,
        graph: &ExecutableGraph,
        profiling_enabled: bool,
    ) -> RuntimeResult<Self> {
        Self::from_stages(
            adapter,
            num_workers,
            prefetch_batches,
            stage_queue_max_bytes,
            graph,
            graph.scheduled_ids().collect(),
            profiling_enabled,
        )
    }

    fn from_stages<S>(
        adapter: Arc<P>,
        num_workers: usize,
        prefetch_batches: usize,
        stage_queue_max_bytes: usize,
        graph: &ExecutableGraph<S>,
        order: Vec<PhysNodeId>,
        profiling_enabled: bool,
    ) -> RuntimeResult<Self> {
        let batch_size = adapter.batch_size();
        if batch_size == 0 {
            return Err(runtime_error(
                "physical pipeline batch size must be greater than 0",
            ));
        }

        let explanation = graph.explain_order(&order).map_err(graph_runtime_error)?;
        let mut positions = vec![0usize; graph.nodes().len()];
        let mut previous = None;
        let mut stage = 0;
        let mut sampler_node = None;
        let mut source_node = None;
        let mut decode_node = None;
        let mut sample_node = None;
        let mut batch_node = None;
        let mut batch_kernel = None;
        let mut transfer_nodes = Vec::new();
        for (position, id) in order.into_iter().enumerate() {
            let node = graph.node(id).map_err(graph_runtime_error)?;
            if node.inputs.iter().copied().ne(previous) {
                return Err(runtime_error(format!(
                    "typed pipeline requires a linear edge into p{}",
                    id.index(),
                )));
            }
            positions[id.index()] = position;
            previous = Some(id);
            let next_stage = match node.kind {
                PhysicalNodeKind::Sampler => {
                    sampler_node.get_or_insert(id);
                    0
                }
                PhysicalNodeKind::Source => {
                    if source_node.replace(id).is_some() {
                        return Err(runtime_error("typed pipeline requires one source"));
                    }
                    1
                }
                PhysicalNodeKind::Kernel(KernelStage::Decode) => {
                    decode_node.get_or_insert(id);
                    2
                }
                PhysicalNodeKind::Kernel(KernelStage::Sample) => {
                    sample_node.get_or_insert(id);
                    3
                }
                PhysicalNodeKind::Batch => {
                    if batch_node.replace(id).is_some() {
                        return Err(runtime_error("typed pipeline requires one batch barrier"));
                    }
                    4
                }
                PhysicalNodeKind::Kernel(KernelStage::Batch) => {
                    batch_kernel.get_or_insert(id);
                    5
                }
                PhysicalNodeKind::Sink => 6,
                PhysicalNodeKind::Transfer(kind) => {
                    let target = node.transfer_target.clone().ok_or_else(|| {
                        runtime_error(format!("transfer node p{} has no target lane", id.index()))
                    })?;
                    transfer_nodes.push((id, kind, target));
                    stage
                }
                PhysicalNodeKind::Cache => stage,
            };
            if next_stage < stage {
                return Err(runtime_error(format!(
                    "typed pipeline stage order is invalid at p{} ({})",
                    id.index(),
                    node.kind,
                )));
            }
            stage = next_stage;
        }
        let source_node = source_node
            .ok_or_else(|| runtime_error("physical pipeline graph has no source node"))?;
        let batch_node =
            batch_node.ok_or_else(|| runtime_error("physical pipeline graph has no batch node"))?;
        let root = graph.root().map_err(graph_runtime_error)?;
        if graph.node(root).map_err(graph_runtime_error)?.kind != PhysicalNodeKind::Sink {
            return Err(runtime_error("physical pipeline graph root must be a sink"));
        }
        if transfer_nodes.len() > 1 {
            return Err(runtime_error(
                "the initial physical pipeline supports one transfer boundary",
            ));
        }
        let batch_kernel_node = batch_kernel.unwrap_or(if transfer_nodes.is_empty() {
            root
        } else {
            batch_node
        });
        let device_batch_kernel = batch_kernel.is_some_and(|kernel| {
            matches!(
                graph.node(kernel).map(|node| &node.lane),
                Ok(ExecutionLane::Device { .. })
            )
        });
        if let Some((transfer, _, _)) = transfer_nodes.first() {
            let expected_consumer = if device_batch_kernel {
                batch_kernel_node
            } else {
                root
            };
            let consumer_inputs = graph
                .node(expected_consumer)
                .map_err(graph_runtime_error)?
                .inputs
                .as_slice();
            let is_after_batch = positions[transfer.index()] > positions[batch_node.index()];
            let is_before_consumer =
                positions[transfer.index()] < positions[expected_consumer.index()];
            if !is_after_batch
                || !is_before_consumer
                || consumer_inputs != std::slice::from_ref(transfer)
            {
                return Err(runtime_error(
                    "the initial physical pipeline requires its transfer to feed the device batch kernel or sink directly",
                ));
            }
        }
        if !device_batch_kernel
            && transfer_nodes.iter().any(|(transfer, _, _)| {
                positions[transfer.index()] <= positions[batch_kernel_node.index()]
            })
        {
            return Err(runtime_error(
                "CPU batch kernels must precede the explicit transfer boundary",
            ));
        }

        let max_in_flight_batches = prefetch_batches
            .checked_add(1)
            .ok_or_else(|| runtime_error("stage graph batch window overflow"))?;
        let queue_limits = StageQueueLimits {
            max_items: max_in_flight_batches,
            max_bytes: stage_queue_max_bytes,
        }
        .validate()?;
        let batch_kernel_node = batch_kernel.unwrap_or(if transfer_nodes.is_empty() {
            root
        } else {
            batch_node
        });
        let decode_node = decode_node.unwrap_or(source_node);
        let device_target = graph
            .node(batch_kernel_node)
            .map_err(graph_runtime_error)?
            .lane
            .clone();
        let nodes = StageNodes {
            source: source_node,
            decode: decode_node,
            sample: sample_node,
            batch: batch_node,
            batch_kernel: batch_kernel_node,
            sink: root,
            device_batch_kernel,
            device_target,
            transfer_nodes,
        };
        let profiler = if profiling_enabled {
            PhysicalProfiler::enabled(graph.nodes().len())
        } else {
            PhysicalProfiler::default()
        };
        // CPU-only graphs need cross-batch worker prefetch, but no persistent
        // source/decode/transfer/device stage threads.
        let cpu_only_path = nodes.transfer_nodes.is_empty() && !nodes.device_batch_kernel;
        let chunk_size = if num_workers <= 1 {
            batch_size
        } else if let Some(hint) = adapter.worker_chunk_size_hint() {
            hint.clamp(1, batch_size)
        } else {
            batch_size
                .div_ceil(num_workers.saturating_mul(2))
                .clamp(1, 8)
        };
        let worker_capacity = if cpu_only_path && !adapter.is_batch_native() && num_workers > 0 {
            batch_size
                .div_ceil(chunk_size)
                .checked_mul(max_in_flight_batches)
                .ok_or_else(|| runtime_error("worker queue capacity overflow"))?
        } else {
            batch_size
        };
        let (stages, cpu_only) = if cpu_only_path {
            let workers = if num_workers > 0 && !adapter.is_batch_native() {
                if profiler.is_enabled() {
                    Some(make_cpu_worker_pool::<true, P>(
                        Arc::clone(&adapter),
                        nodes.clone(),
                        profiler.clone(),
                        num_workers,
                        worker_capacity,
                    )?)
                } else {
                    Some(make_cpu_worker_pool::<false, P>(
                        Arc::clone(&adapter),
                        nodes.clone(),
                        profiler.clone(),
                        num_workers,
                        worker_capacity,
                    )?)
                }
            } else {
                None
            };
            (
                None,
                Some(CpuOnlyPipeline {
                    nodes,
                    chunk_size,
                    workers,
                    pending: PrefetchCoordinator::new(max_in_flight_batches),
                }),
            )
        } else {
            let inter_sample_workers = if adapter.is_batch_native() {
                0
            } else {
                num_workers
            };
            let stages = PersistentStageGraph::new(
                Arc::clone(&adapter),
                inter_sample_workers,
                batch_size,
                queue_limits,
                nodes,
                profiler.clone(),
            )?;
            (Some(stages), None)
        };

        Ok(Self {
            adapter,
            max_in_flight_batches,
            explanation,
            sampler_node,
            stages,
            cpu_only,
            stage_queue_limits: queue_limits,
            profiler,
            num_workers,
            next_sequence_id: 0,
            next_output_sequence_id: 0,
            in_flight_batches: 0,
            source_exhausted: false,
            failed: false,
        })
    }

    pub fn physical_explain(&mut self) -> Result<String, RuntimeError> {
        let mut explanation = self.explanation.to_string();
        explanation.push_str(&format!(
            "Runtime parallelism: inter_sample_workers={} intra_op=backend_managed\n",
            self.num_workers
        ));
        if let Some(stages) = &self.stages {
            explanation.push_str(&stages.queue_explain());
        } else {
            explanation.push_str(
                "Runtime path: fused CPU pull executor (source, sample, and batch; optional decode)\nMemory limits: stage_queue_bytes=not_applicable managed_executor_budget=unavailable; profiling_bytes=reported_logical_payload\n",
            );
        }
        Ok(explanation)
    }

    pub fn profiler(&self) -> PhysicalProfiler {
        self.profiler.clone()
    }

    pub fn next_batch(
        &mut self,
        sampler: &mut IndexSampler,
    ) -> Result<Option<P::Batch>, PipelineError<P::Error>> {
        if self.cpu_only.is_some() {
            return self.next_batch_cpu_only(sampler);
        }

        if self.failed {
            return Err(PipelineError::Runtime(runtime_error(
                "loader is in failed state after a previous iteration error",
            )));
        }

        while self.in_flight_batches < self.max_in_flight_batches && !self.source_exhausted {
            let started = self.profiler.is_enabled().then(Instant::now);
            let Some(indices) = sampler.next_indices(self.adapter.batch_size()) else {
                self.source_exhausted = true;
                self.stages
                    .as_ref()
                    .expect("non-CPU path has a persistent stage graph")
                    .close_requests();
                break;
            };
            if self.adapter.drop_last() && indices.len() < self.adapter.batch_size() {
                self.source_exhausted = true;
                self.stages
                    .as_ref()
                    .expect("non-CPU path has a persistent stage graph")
                    .close_requests();
                break;
            }
            let sequence_id = self.next_sequence_id;
            if let (Some(node), Some(started)) = (self.sampler_node, started) {
                let bytes = indices.len().saturating_mul(std::mem::size_of::<usize>());
                self.profiler.record(node, started.elapsed(), 0, bytes);
            }
            let waited = match self
                .stages
                .as_ref()
                .expect("non-CPU path has a persistent stage graph")
                .submit(sequence_id, indices)
            {
                Ok(waited) => waited,
                Err(error) => {
                    self.failed = true;
                    self.stages
                        .as_ref()
                        .expect("non-CPU path has a persistent stage graph")
                        .cancel_upstream();
                    return Err(PipelineError::Runtime(error));
                }
            };
            if let Some(node) = self.sampler_node {
                self.profiler.record_wait(node, waited);
            }
            self.next_sequence_id = self.next_sequence_id.checked_add(1).ok_or_else(|| {
                self.failed = true;
                PipelineError::Runtime(runtime_error("stage sequence id overflow"))
            })?;
            self.in_flight_batches += 1;
        }

        if self.in_flight_batches == 0 && self.source_exhausted {
            return Ok(None);
        }

        let (message, waited) = self
            .stages
            .as_ref()
            .expect("non-CPU path has a persistent stage graph")
            .recv_output()
            .map_err(PipelineError::Runtime)?;
        self.profiler.record_wait(self.explanation.root, waited);
        let Some(message) = message else {
            self.failed = true;
            self.stages
                .as_ref()
                .expect("non-CPU path has a persistent stage graph")
                .cancel_upstream();
            return if self.in_flight_batches == 0 && self.source_exhausted {
                Ok(None)
            } else {
                Err(PipelineError::Runtime(runtime_error(
                    "stage graph ended before all submitted sequences reached the sink",
                )))
            };
        };
        if message.sequence_id != self.next_output_sequence_id {
            self.failed = true;
            self.stages
                .as_ref()
                .expect("non-CPU path has a persistent stage graph")
                .cancel_upstream();
            return Err(PipelineError::Runtime(runtime_error(format!(
                "stage graph delivered sequence {}, expected {}",
                message.sequence_id, self.next_output_sequence_id
            ))));
        }
        self.next_output_sequence_id = match self.next_output_sequence_id.checked_add(1) {
            Some(sequence_id) => sequence_id,
            None => {
                self.failed = true;
                self.stages
                    .as_ref()
                    .expect("non-CPU path has a persistent stage graph")
                    .cancel_upstream();
                return Err(PipelineError::Runtime(runtime_error(
                    "output sequence id overflow",
                )));
            }
        };
        self.in_flight_batches = self.in_flight_batches.saturating_sub(1);
        match message.value {
            Ok(batch) => Ok(Some(batch)),
            Err(error) => {
                self.failed = true;
                self.stages
                    .as_ref()
                    .expect("non-CPU path has a persistent stage graph")
                    .cancel_upstream();
                Err(error)
            }
        }
    }

    fn next_batch_cpu_only(
        &mut self,
        sampler: &mut IndexSampler,
    ) -> Result<Option<P::Batch>, PipelineError<P::Error>> {
        if self.failed {
            return Err(PipelineError::Runtime(runtime_error(
                "loader is in failed state after a previous iteration error",
            )));
        }

        let cpu_only = self
            .cpu_only
            .as_mut()
            .expect("CPU-only path has a pull executor");
        let result = if self.profiler.is_enabled() {
            catch_unwind(AssertUnwindSafe(|| {
                next_cpu_batch::<true, P>(
                    &self.adapter,
                    cpu_only,
                    sampler,
                    self.max_in_flight_batches,
                    &mut self.source_exhausted,
                    self.sampler_node,
                    &self.profiler,
                )
            }))
        } else {
            catch_unwind(AssertUnwindSafe(|| {
                next_cpu_batch::<false, P>(
                    &self.adapter,
                    cpu_only,
                    sampler,
                    self.max_in_flight_batches,
                    &mut self.source_exhausted,
                    self.sampler_node,
                    &self.profiler,
                )
            }))
        }
        .unwrap_or_else(|_| {
            Err(PipelineError::Runtime(runtime_error(
                "CPU fused pipeline batch panicked",
            )))
        });
        if result.is_err() {
            self.failed = true;
            if let Some(cpu_only) = &mut self.cpu_only {
                cpu_only.workers.take();
            }
        }
        result
    }

    pub fn max_in_flight_batches(&self) -> usize {
        self.max_in_flight_batches
    }

    pub fn stage_queue_limits(&self) -> StageQueueLimits {
        self.stage_queue_limits
    }
}

fn make_cpu_worker_pool<const PROFILE: bool, P: PhysicalPipelineAdapter>(
    adapter: Arc<P>,
    nodes: StageNodes,
    profiler: PhysicalProfiler,
    workers: usize,
    capacity: usize,
) -> RuntimeResult<WorkerPool<Vec<(usize, P::Sample)>, Vec<P::Output>, P::Error>> {
    let panic_adapter = Arc::clone(&adapter);
    WorkerPool::new(
        workers,
        capacity,
        move |samples: Vec<(usize, P::Sample)>, _chunk_start| {
            let mut outputs = Vec::with_capacity(samples.len());
            for (sample_index, sample) in samples {
                outputs.push(process_cpu_sample::<PROFILE, P>(
                    &adapter,
                    sample,
                    sample_index,
                    &nodes,
                    &profiler,
                )?);
            }
            Ok(outputs)
        },
        move |worker, chunk_start| panic_adapter.worker_panic_error(worker, chunk_start),
    )
}

fn next_cpu_batch<const PROFILE: bool, P: PhysicalPipelineAdapter>(
    adapter: &Arc<P>,
    cpu_only: &mut CpuOnlyPipeline<P>,
    sampler: &mut IndexSampler,
    max_in_flight_batches: usize,
    source_exhausted: &mut bool,
    sampler_node: Option<PhysNodeId>,
    profiler: &PhysicalProfiler,
) -> Result<Option<P::Batch>, PipelineError<P::Error>> {
    if let Some(pool) = cpu_only.workers.as_ref() {
        loop {
            while cpu_only.pending.in_flight < max_in_flight_batches && !cpu_only.pending.closed {
                let Some(indices) = take_cpu_indices::<PROFILE, P>(
                    adapter.as_ref(),
                    sampler,
                    sampler_node,
                    profiler,
                ) else {
                    *source_exhausted = true;
                    cpu_only.pending.closed = true;
                    break;
                };
                let samples =
                    fetch_cpu_samples::<PROFILE, P>(adapter, &indices, &cpu_only.nodes, profiler)?;
                cpu_only
                    .pending
                    .submit_chunked(indices, samples, cpu_only.chunk_size, pool)
                    .map_err(PipelineError::Runtime)?;
            }

            if let Some(pending) = cpu_only
                .pending
                .take_ready()
                .map_err(PipelineError::Runtime)?
            {
                let (indices, outputs) = pending.into_parts();
                return finish_cpu_batch::<PROFILE, P>(
                    adapter,
                    outputs.map(|output| output.map_err(PipelineError::Runtime)),
                    &indices,
                    &cpu_only.nodes,
                    profiler,
                )
                .map(Some);
            }

            if cpu_only.pending.closed && cpu_only.pending.in_flight == 0 {
                return Ok(None);
            }

            let result = pool.recv().map_err(PipelineError::Runtime)?;
            match result.result {
                Ok(outputs) => cpu_only
                    .pending
                    .record_chunk(result.batch_id, result.position, outputs)
                    .map_err(PipelineError::Runtime)?,
                Err(error) => return Err(PipelineError::Domain(error)),
            }
        }
    }

    let Some(indices) =
        take_cpu_indices::<PROFILE, P>(adapter.as_ref(), sampler, sampler_node, profiler)
    else {
        *source_exhausted = true;
        return Ok(None);
    };

    if adapter.is_batch_native() {
        let started = PROFILE.then(Instant::now);
        let batch = adapter
            .fetch_batch(&indices)
            .map_err(PipelineError::Domain)?
            .ok_or_else(|| {
                PipelineError::Runtime(runtime_error("batch-native source capability disappeared"))
            })?;
        if PROFILE {
            let source_bytes = adapter
                .batch_bytes(&batch)
                .saturating_add(indices.len().saturating_mul(std::mem::size_of::<usize>()));
            profiler.record(
                cpu_only.nodes.source,
                started.expect("profiling start set").elapsed(),
                0,
                source_bytes,
            );
        }
        return apply_cpu_batch::<PROFILE, P>(adapter, batch, &indices, &cpu_only.nodes, profiler)
            .map(Some);
    }

    let samples = fetch_cpu_samples::<PROFILE, P>(adapter, &indices, &cpu_only.nodes, profiler)?;
    let mut outputs = Vec::with_capacity(samples.len());
    for (sample_index, sample) in indices.iter().copied().zip(samples) {
        outputs.push(
            process_cpu_sample::<PROFILE, P>(
                adapter,
                sample,
                sample_index,
                &cpu_only.nodes,
                profiler,
            )
            .map_err(PipelineError::Domain),
        );
    }
    finish_cpu_batch::<PROFILE, P>(adapter, outputs, &indices, &cpu_only.nodes, profiler).map(Some)
}

fn take_cpu_indices<const PROFILE: bool, P: PhysicalPipelineAdapter>(
    adapter: &P,
    sampler: &mut IndexSampler,
    sampler_node: Option<PhysNodeId>,
    profiler: &PhysicalProfiler,
) -> Option<Vec<usize>> {
    let started = PROFILE.then(Instant::now);
    let indices = sampler.next_indices(adapter.batch_size())?;
    let indices = if adapter.drop_last() && indices.len() < adapter.batch_size() {
        None
    } else {
        Some(indices)
    };
    if PROFILE && let Some(node) = sampler_node {
        let bytes = indices
            .as_ref()
            .map(|indices| indices.len().saturating_mul(std::mem::size_of::<usize>()))
            .unwrap_or(0);
        profiler.record(
            node,
            started.expect("profiling start set").elapsed(),
            0,
            bytes,
        );
    }
    indices
}

fn fetch_cpu_samples<const PROFILE: bool, P: PhysicalPipelineAdapter>(
    adapter: &Arc<P>,
    indices: &[usize],
    nodes: &StageNodes,
    profiler: &PhysicalProfiler,
) -> Result<Vec<P::Sample>, PipelineError<P::Error>> {
    let started = PROFILE.then(Instant::now);
    let samples = adapter
        .fetch_samples(indices)
        .map_err(PipelineError::Domain)?;
    if samples.len() != indices.len() {
        return Err(PipelineError::Runtime(runtime_error(format!(
            "source returned {} samples for {} indices",
            samples.len(),
            indices.len()
        ))));
    }
    if PROFILE {
        let sample_bytes = samples.iter().fold(0usize, |total, sample| {
            total.saturating_add(adapter.sample_bytes(sample))
        });
        profiler.record(
            nodes.source,
            started.expect("profiling start set").elapsed(),
            0,
            sample_bytes,
        );
    }
    Ok(samples)
}

fn process_cpu_sample<const PROFILE: bool, P: PhysicalPipelineAdapter>(
    adapter: &Arc<P>,
    sample: P::Sample,
    sample_index: usize,
    nodes: &StageNodes,
    profiler: &PhysicalProfiler,
) -> Result<P::Output, P::Error> {
    let sample = if nodes.decode != nodes.source {
        let started = PROFILE.then(Instant::now);
        let input_bytes = if PROFILE {
            adapter.sample_bytes(&sample)
        } else {
            0
        };
        let result = adapter.decode_sample(sample, sample_index);
        if PROFILE {
            let output_bytes = result
                .as_ref()
                .map(|sample| adapter.sample_bytes(sample))
                .unwrap_or(0);
            profiler.record(
                nodes.decode,
                started.expect("profiling start set").elapsed(),
                input_bytes,
                output_bytes,
            );
        }
        result?
    } else {
        sample
    };

    let started = PROFILE.then(Instant::now);
    let input_bytes = if PROFILE {
        adapter.sample_bytes(&sample)
    } else {
        0
    };
    let result = adapter.process_sample(sample, sample_index);
    if PROFILE {
        let output_bytes = result
            .as_ref()
            .map(|output| adapter.output_bytes(output))
            .unwrap_or(0);
        profiler.record(
            nodes.sample.unwrap_or(nodes.decode),
            started.expect("profiling start set").elapsed(),
            input_bytes,
            output_bytes,
        );
    }
    result
}

fn finish_cpu_batch<const PROFILE: bool, P: PhysicalPipelineAdapter>(
    adapter: &Arc<P>,
    outputs: impl IntoIterator<Item = Result<P::Output, PipelineError<P::Error>>>,
    indices: &[usize],
    nodes: &StageNodes,
    profiler: &PhysicalProfiler,
) -> Result<P::Batch, PipelineError<P::Error>> {
    let started = PROFILE.then(Instant::now);
    let capacity = indices.len();
    let mut builder = adapter.batch_builder(capacity);
    for output in outputs {
        adapter
            .push_batch_sample(&mut builder, output?)
            .map_err(PipelineError::Domain)?;
    }
    let batch = adapter
        .finish_batch(builder)
        .map_err(PipelineError::Domain)?;
    if PROFILE {
        profiler.record(
            nodes.batch,
            started.expect("profiling start set").elapsed(),
            0,
            adapter.batch_bytes(&batch),
        );
    }
    apply_cpu_batch::<PROFILE, P>(adapter, batch, indices, nodes, profiler)
}

fn apply_cpu_batch<const PROFILE: bool, P: PhysicalPipelineAdapter>(
    adapter: &Arc<P>,
    batch: P::Batch,
    indices: &[usize],
    nodes: &StageNodes,
    profiler: &PhysicalProfiler,
) -> Result<P::Batch, PipelineError<P::Error>> {
    let started = PROFILE.then(Instant::now);
    let input_bytes = if PROFILE {
        adapter.batch_bytes(&batch)
    } else {
        0
    };
    let batch = adapter
        .apply_batch_with_indices(batch, indices)
        .map_err(PipelineError::Domain)?;
    if PROFILE {
        profiler.record(
            nodes.batch_kernel,
            started.expect("profiling start set").elapsed(),
            input_bytes,
            adapter.batch_bytes(&batch),
        );
    }
    Ok(batch)
}

fn graph_runtime_error(error: impl fmt::Display) -> RuntimeError {
    runtime_error(format!("invalid physical pipeline graph: {error}"))
}

fn default_graph(
    batch_native: bool,
) -> Result<ExecutableGraph<()>, crate::physical::ScheduleError> {
    let mut graph = ExecutableGraph::new();
    let sampler = graph.add_node(
        None,
        PhysicalNodeSpec::new(PhysicalNodeKind::Sampler, ExecutionLane::Cpu),
        [],
    );
    let source = graph.add_node(
        None,
        PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Io),
        [sampler],
    );
    let decode = graph.add_node(
        None,
        PhysicalNodeSpec::new(
            PhysicalNodeKind::Kernel(KernelStage::Decode),
            ExecutionLane::Cpu,
        ),
        [source],
    );
    let sample_input = if batch_native {
        decode
    } else {
        graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Sample),
                ExecutionLane::Cpu,
            ),
            [decode],
        )
    };
    let batch = graph.add_node(
        None,
        PhysicalNodeSpec::new(PhysicalNodeKind::Batch, ExecutionLane::Cpu),
        [sample_input],
    );
    let batch_kernel = graph.add_node(
        None,
        PhysicalNodeSpec::new(
            PhysicalNodeKind::Kernel(KernelStage::Batch),
            ExecutionLane::Cpu,
        ),
        [batch],
    );
    let sink = graph.add_node(
        None,
        PhysicalNodeSpec::new(PhysicalNodeKind::Sink, ExecutionLane::Cpu),
        [batch_kernel],
    );
    graph.set_root(sink)?;
    graph.validate()?;
    Ok(graph)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physical::TransferKind;
    use rivet_data::sampler::SamplerPlan;
    use rivet_plan::DeviceClass;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    #[derive(Default)]
    struct OverlapProbe {
        device_started: std::sync::atomic::AtomicBool,
        source_during_device: AtomicUsize,
    }

    struct Adapter {
        calls: AtomicUsize,
        transfers: AtomicUsize,
        fail_transfer: bool,
        overlap_probe: Option<Arc<OverlapProbe>>,
    }

    impl PhysicalPipelineAdapter for Adapter {
        type Sample = usize;
        type Output = usize;
        type Batch = Vec<usize>;
        type BatchBuilder = Vec<usize>;
        type Error = String;

        fn batch_size(&self) -> usize {
            3
        }
        fn drop_last(&self) -> bool {
            false
        }
        fn is_batch_native(&self) -> bool {
            false
        }
        fn fetch_samples(&self, indices: &[usize]) -> Result<Vec<usize>, String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if let Some(probe) = &self.overlap_probe {
                thread::sleep(Duration::from_millis(30));
                if probe.device_started.load(Ordering::Relaxed) {
                    probe.source_during_device.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(indices.to_vec())
        }
        fn process_sample(&self, sample: usize, index: usize) -> Result<usize, String> {
            Ok(sample + index)
        }
        fn worker_panic_error(&self, worker: usize, index: usize) -> String {
            format!("worker {worker} panicked at {index}")
        }
        fn batch_builder(&self, capacity: usize) -> Vec<usize> {
            Vec::with_capacity(capacity)
        }
        fn push_batch_sample(&self, builder: &mut Vec<usize>, sample: usize) -> Result<(), String> {
            builder.push(sample);
            Ok(())
        }
        fn finish_batch(&self, builder: Vec<usize>) -> Result<Vec<usize>, String> {
            Ok(builder)
        }
        fn batch_bytes(&self, batch: &Vec<usize>) -> usize {
            batch.len() * std::mem::size_of::<usize>()
        }
        fn sample_bytes(&self, _sample: &usize) -> usize {
            std::mem::size_of::<usize>()
        }
        fn output_bytes(&self, _output: &usize) -> usize {
            std::mem::size_of::<usize>()
        }
        fn apply_batch(&self, batch: Vec<usize>) -> Result<Vec<usize>, String> {
            Ok(batch)
        }
        fn transfer_batch(
            &self,
            batch: Vec<usize>,
            kind: TransferKind,
            target: ExecutionLane,
        ) -> Result<Vec<usize>, PipelineError<String>> {
            assert_eq!(kind, TransferKind::HostToDevice);
            assert_eq!(
                target,
                ExecutionLane::Device {
                    class: DeviceClass::Metal,
                    ordinal: 0
                }
            );
            if self.fail_transfer {
                return Err(PipelineError::Domain("transfer failed".to_owned()));
            }
            if let Some(probe) = &self.overlap_probe {
                probe.device_started.store(true, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(120));
            }
            self.transfers.fetch_add(1, Ordering::Relaxed);
            Ok(batch)
        }
    }

    fn h2d_graph() -> (ExecutableGraph<()>, PhysNodeId) {
        let mut graph = ExecutableGraph::new();
        let sampler = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sampler, ExecutionLane::Cpu),
            [],
        );
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Io),
            [sampler],
        );
        let sample = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Sample),
                ExecutionLane::Cpu,
            ),
            [source],
        );
        let batch = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Batch, ExecutionLane::Cpu),
            [sample],
        );
        let batch_kernel = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Batch),
                ExecutionLane::Cpu,
            ),
            [batch],
        );
        let transfer = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Transfer(TransferKind::HostToDevice),
                ExecutionLane::Transfer,
            )
            .with_transfer_target(ExecutionLane::Device {
                class: DeviceClass::Metal,
                ordinal: 0,
            }),
            [batch_kernel],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Sink,
                ExecutionLane::Device {
                    class: DeviceClass::Metal,
                    ordinal: 0,
                },
            ),
            [transfer],
        );
        graph.set_root(sink).unwrap();
        (graph, transfer)
    }

    #[test]
    fn physical_runtime_preserves_order_for_inline_and_worker_lanes() {
        for workers in [0, 3] {
            let adapter = Arc::new(Adapter {
                calls: AtomicUsize::new(0),
                transfers: AtomicUsize::new(0),
                fail_transfer: false,
                overlap_probe: None,
            });
            let mut executor = PhysicalPipelineExecutor::new(adapter, workers, 2).unwrap();
            let mut sampler = IndexSampler::new(
                SamplerPlan::Permutation {
                    indices: vec![2, 0, 1, 4, 3],
                },
                0,
            );
            let mut batches = Vec::new();
            while let Some(batch) = executor.next_batch(&mut sampler).unwrap() {
                batches.push(batch);
            }
            assert_eq!(batches, vec![vec![4, 0, 2], vec![8, 6]]);
            assert!(
                executor
                    .physical_explain()
                    .unwrap()
                    .contains("SampleKernel")
            );
        }
    }

    #[test]
    fn typed_pipeline_rejects_a_second_sample_stage_after_batch() {
        let adapter = Arc::new(Adapter {
            calls: AtomicUsize::new(0),
            transfers: AtomicUsize::new(0),
            fail_transfer: false,
            overlap_probe: None,
        });
        let mut graph = ExecutableGraph::new();
        let mut previous = None;
        for kind in [
            PhysicalNodeKind::Source,
            PhysicalNodeKind::Kernel(KernelStage::Sample),
            PhysicalNodeKind::Batch,
            PhysicalNodeKind::Kernel(KernelStage::Sample),
            PhysicalNodeKind::Sink,
        ] {
            previous = Some(graph.add_node(
                None,
                PhysicalNodeSpec::new(kind, ExecutionLane::Cpu),
                previous,
            ));
        }
        graph.set_root(previous.unwrap()).unwrap();
        assert!(
            PhysicalPipelineExecutor::with_graph(adapter, 0, 0, graph)
                .err()
                .unwrap()
                .to_string()
                .contains("stage order")
        );
    }

    #[test]
    fn persistent_stages_overlap_source_with_device_work_and_keep_sequence_order() {
        let probe = Arc::new(OverlapProbe::default());
        let adapter = Arc::new(Adapter {
            calls: AtomicUsize::new(0),
            transfers: AtomicUsize::new(0),
            fail_transfer: false,
            overlap_probe: Some(Arc::clone(&probe)),
        });
        let (graph, transfer) = h2d_graph();
        let sink = graph.root().unwrap();
        let mut executor = PhysicalPipelineExecutor::with_graph_limits_and_profiling(
            adapter,
            3,
            2,
            512 * 1024 * 1024,
            graph,
            true,
        )
        .unwrap();
        assert_eq!(executor.stage_queue_limits().max_items, 3);
        assert!(executor.stage_queue_limits().max_bytes > 0);

        let mut sampler = IndexSampler::new(SamplerPlan::Sequential { start: 0, end: 9 }, 0);
        let mut batches = Vec::new();
        while let Some(batch) = executor.next_batch(&mut sampler).unwrap() {
            batches.push(batch);
        }
        assert_eq!(batches, [vec![0, 2, 4], vec![6, 8, 10], vec![12, 14, 16]]);
        assert!(probe.source_during_device.load(Ordering::Relaxed) > 0);

        let profile = executor.profiler().snapshot();
        assert!(profile[&transfer].elapsed >= Duration::from_millis(120));
        assert!(profile[&sink].wait_elapsed > Duration::ZERO);
        assert!(profile[&sink].wait_events > 0);
        assert!(profile.values().any(|node| node.executions > 0));
        let explanation = executor.physical_explain().unwrap();
        assert!(explanation.contains("Runtime stage queues:"));
        assert!(explanation.contains("inter_sample_workers=3"));
        assert!(explanation.contains("Sampler->Source: max_items=3"));
        assert!(explanation.contains("CPU->Transfer: max_items=3"));
        assert!(explanation.contains("Transfer->Sink: max_items=3"));
        assert!(explanation.contains("max_items=3"));
        assert!(explanation.contains("max_bytes="));
    }

    #[test]
    fn worker_batch_prefetch_limit_is_explicit_and_checked() {
        let adapter = Arc::new(Adapter {
            calls: AtomicUsize::new(0),
            transfers: AtomicUsize::new(0),
            fail_transfer: false,
            overlap_probe: None,
        });
        let executor = PhysicalPipelineExecutor::new(adapter, 2, 4).unwrap();
        assert_eq!(executor.max_in_flight_batches(), 5);
    }

    #[test]
    fn cpu_fused_path_does_not_apply_stage_queue_byte_limits() {
        let adapter = Arc::new(Adapter {
            calls: AtomicUsize::new(0),
            transfers: AtomicUsize::new(0),
            fail_transfer: false,
            overlap_probe: None,
        });
        let graph = default_graph(false).unwrap();
        let mut executor =
            PhysicalPipelineExecutor::with_graph_limits(adapter, 0, 0, 24, graph).unwrap();
        let mut sampler = IndexSampler::new(SamplerPlan::Sequential { start: 0, end: 3 }, 0);
        assert_eq!(executor.stage_queue_limits().max_bytes, 24);
        assert_eq!(
            executor.next_batch(&mut sampler).unwrap(),
            Some(vec![0, 2, 4])
        );
    }

    #[test]
    fn physical_runtime_executes_and_profiles_explicit_transfer() {
        let adapter = Arc::new(Adapter {
            calls: AtomicUsize::new(0),
            transfers: AtomicUsize::new(0),
            fail_transfer: false,
            overlap_probe: None,
        });
        let (graph, transfer) = h2d_graph();

        let mut executor = PhysicalPipelineExecutor::with_graph_limits_and_profiling(
            adapter.clone(),
            0,
            0,
            512 * 1024 * 1024,
            graph,
            true,
        )
        .unwrap();
        let mut sampler = IndexSampler::new(SamplerPlan::Sequential { start: 0, end: 2 }, 0);
        let output = executor.next_batch(&mut sampler).unwrap().unwrap();
        assert_eq!(output, [0, 2]);
        assert_eq!(adapter.transfers.load(Ordering::Relaxed), 1);
        let profile = executor.profiler().snapshot();
        assert_eq!(profile[&transfer].executions, 1);
        assert_eq!(
            profile[&transfer].input_bytes,
            2 * std::mem::size_of::<usize>() as u64
        );
        assert_eq!(
            profile[&transfer].output_bytes,
            profile[&transfer].input_bytes
        );
    }

    #[test]
    fn transfer_failure_is_reported_and_makes_the_executor_terminal() {
        let adapter = Arc::new(Adapter {
            calls: AtomicUsize::new(0),
            transfers: AtomicUsize::new(0),
            fail_transfer: true,
            overlap_probe: None,
        });
        let (graph, _) = h2d_graph();
        let mut executor = PhysicalPipelineExecutor::with_graph(adapter, 0, 0, graph).unwrap();
        let mut sampler = IndexSampler::new(SamplerPlan::Sequential { start: 0, end: 2 }, 0);
        assert!(matches!(
            executor.next_batch(&mut sampler),
            Err(PipelineError::Domain(error)) if error == "transfer failed"
        ));
        assert!(matches!(
            executor.next_batch(&mut sampler),
            Err(PipelineError::Runtime(RuntimeError::Message(message)))
                if message.contains("failed state")
        ));
    }
}
