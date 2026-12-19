//! Device barriers include dropped outputs and work from other clients.
//! Store completion fences only. Never wait while holding a queue lock.

use std::{
    collections::HashMap,
    sync::{LazyLock, Mutex},
};

use ryft_pjrt::ExecutionFence;

use crate::{Error, PjrtDevice, Result};

const BATCH: usize = 32;

#[derive(Default)]
struct Pending {
    sequence: u64,
    work: Vec<(u64, ExecutionFence)>,
    sweep_at: usize,
}

impl Pending {
    fn push(&mut self, fence: &ExecutionFence) {
        self.sequence += 1;
        self.work.push((self.sequence, fence.clone()));
        if self.work.len() >= self.sweep_at.max(BATCH) {
            self.prune();
        }
    }

    fn prune(&mut self) {
        // Keep failures until a barrier reports them. If a large backlog
        // remains, amortize its next scan over at least as many submissions.
        self.work.retain(|(_, f)| !matches!(f.is_ready(), Ok(true)));
        self.sweep_at = self.work.len() + self.work.len().max(BATCH);
    }

    fn snapshot(&mut self) -> Option<Batch> {
        if self.work.is_empty() {
            return None;
        }
        self.prune();
        let ((_, last), earlier) = self.work.split_last()?;
        Some(Batch {
            sequence: self.sequence,
            last: last.clone(),
            earlier: earlier.iter().map(|(_, f)| f.clone()).collect(),
        })
    }

    fn retire(&mut self, sequence: u64) {
        let end = self.work.partition_point(|(id, _)| *id <= sequence);
        self.work.drain(..end);
        self.sweep_at = self.work.len() + self.work.len().max(BATCH);
    }
}

struct Batch {
    sequence: u64,
    last: ExecutionFence,
    earlier: Vec<ExecutionFence>,
}

impl Batch {
    fn wait(&self) -> Result<()> {
        // Waiting on the newest launch first usually lets earlier work
        // finish in parallel. Check every fence even after an error and
        // report the first failure in submission order.
        let mut result = self.last.block_until_ready();
        for fence in self.earlier.iter().rev() {
            result = fence.block_until_ready().and(result);
        }
        result.map_err(Error::Runtime)
    }
}

static CPU: LazyLock<Mutex<Pending>> = LazyLock::new(Default::default);
static CUDA: LazyLock<Mutex<HashMap<usize, Pending>>> = LazyLock::new(Default::default);

impl PjrtDevice {
    fn with_pending<T: Default>(self, f: impl FnOnce(&mut Pending) -> T) -> T {
        match self {
            Self::Cpu => f(&mut CPU.lock().unwrap()),
            Self::Cuda(i) => CUDA.lock().unwrap().get_mut(&i).map(f).unwrap_or_default(),
        }
    }

    pub(super) fn track(self, fence: &ExecutionFence) {
        if matches!(fence.is_ready(), Ok(true)) {
            return;
        }
        match self {
            Self::Cpu => CPU.lock().unwrap().push(fence),
            Self::Cuda(i) => CUDA.lock().unwrap().entry(i).or_default().push(fence),
        }
    }

    /// Wait for previously submitted operations, including dropped results.
    pub fn synchronize(self) -> Result<()> {
        // Concurrent barriers snapshot overlapping generations. Only remove
        // a generation after all its fences have reached a terminal state.
        let Some(batch) = self.with_pending(Pending::snapshot) else {
            return Ok(());
        };
        let result = batch.wait();
        self.with_pending(|pending| pending.retire(batch.sequence));
        result
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::pending::*;
    use crate::{BufferSpec, PjrtClient, PjrtDType};

    #[test]
    fn overlapping_barriers_retain_errors_and_later_work() -> Result<()> {
        let client = PjrtClient::cpu()?;
        let make_dependency = || -> Result<_> {
            let x = client.put_bytes(
                &[1],
                BufferSpec {
                    dims: vec![1],
                    dtype: PjrtDType::U8,
                },
            )?;
            x.block_until_ready()?;
            Ok(Arc::try_unwrap(x.into_inner())
                .ok()
                .expect("unique input")
                .donate_with_control_dependency()?)
        };
        let (a, release_a) = make_dependency()?;
        let (b, release_b) = make_dependency()?;
        let first = ExecutionFence::new(vec![a.ready()?]);
        let second = ExecutionFence::new(vec![b.ready()?]);
        let mut queue = Pending::default();
        for _ in 0..1024 {
            queue.push(&first);
        }
        assert_eq!(queue.sweep_at, 2048);
        let early = queue.snapshot().expect("unfinished first generation");
        release_a(Some(ryft_pjrt::Error::aborted("first")));
        assert!(first.block_until_ready().is_err());
        queue.push(&second);
        // A second barrier must see the failure even after pruning.
        let late = queue.snapshot().expect("overlapping generation");
        assert!(early.wait().is_err());
        queue.retire(early.sequence);
        assert_eq!(queue.work.len(), 1);
        assert!(!second.is_ready()?);
        release_b(None);
        assert!(late.wait().is_err());
        queue.retire(late.sequence);
        assert!(queue.snapshot().is_none());
        Ok(())
    }

    #[test]
    fn completed_batch_needs_no_barrier() {
        let mut queue = Pending::default();
        let ready = ExecutionFence::new(Vec::new());
        for _ in 0..BATCH {
            queue.push(&ready);
        }
        assert!(queue.work.is_empty());
        queue.push(&ready);
        assert!(queue.snapshot().is_none());
    }
}
