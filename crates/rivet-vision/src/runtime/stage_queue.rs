use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

use crate::runtime::{RuntimeResult, runtime_error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageQueueLimits {
    pub max_items: usize,
    /// Legacy name: maximum sum of producer-reported payload weights on ONE
    /// queue. Not backing allocation bytes, execution memory, or RSS.
    pub max_bytes: usize,
}

impl StageQueueLimits {
    pub fn max_queued_payload_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn validate(self) -> RuntimeResult<Self> {
        if self.max_items == 0 {
            return Err(runtime_error(
                "stage queue max_items must be greater than 0",
            ));
        }
        if self.max_bytes == 0 {
            return Err(runtime_error(
                "stage queue max_bytes must be greater than 0",
            ));
        }
        Ok(self)
    }
}

#[derive(Debug)]
pub struct StageMessage<T> {
    pub sequence_id: u64,
    pub bytes: usize,
    pub value: T,
}

struct QueueState<T> {
    items: VecDeque<StageMessage<T>>,
    bytes: usize,
    closed: bool,
    cancelled: bool,
}

struct QueueInner<T> {
    limits: StageQueueLimits,
    state: Mutex<QueueState<T>>,
    readable: Condvar,
    writable: Condvar,
}

/// A FIFO edge between persistent execution stages.
///
/// Both limits are enforced before an item is retained. An item larger than
/// `max_bytes` is rejected so the bound on reported queue weights is strict.
/// Producer weights may be estimates or unreported zero; no allocation or RSS
/// bound follows from this queue. Values are already allocated before send.
pub struct BoundedStageQueue<T> {
    inner: Arc<QueueInner<T>>,
}

impl<T> Clone for BoundedStageQueue<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> BoundedStageQueue<T> {
    pub fn new(limits: StageQueueLimits) -> RuntimeResult<Self> {
        let limits = limits.validate()?;
        Ok(Self {
            inner: Arc::new(QueueInner {
                limits,
                state: Mutex::new(QueueState {
                    items: VecDeque::new(),
                    bytes: 0,
                    closed: false,
                    cancelled: false,
                }),
                readable: Condvar::new(),
                writable: Condvar::new(),
            }),
        })
    }

    #[cfg(test)]
    pub(crate) fn queued_bytes(&self) -> usize {
        self.inner.state.lock().unwrap().bytes
    }
    pub fn limits(&self) -> StageQueueLimits {
        self.inner.limits
    }

    /// Enqueue an item, blocking while either queue budget is exhausted.
    pub fn send(&self, sequence_id: u64, value: T, bytes: usize) -> RuntimeResult<()> {
        if bytes > self.inner.limits.max_bytes {
            return Err(runtime_error(format!(
                "stage item {sequence_id} is {bytes} bytes, exceeding queue max_bytes {} (producer-reported payload weights; queued only)",
                self.inner.limits.max_bytes
            )));
        }

        let mut state = self.inner.state.lock().expect("stage queue poisoned");
        loop {
            if state.closed || state.cancelled {
                return Err(runtime_error("stage queue is closed"));
            }
            let has_item_capacity = state.items.len() < self.inner.limits.max_items;
            let has_byte_capacity = state
                .bytes
                .checked_add(bytes)
                .is_some_and(|total| total <= self.inner.limits.max_bytes);
            if has_item_capacity && has_byte_capacity {
                state.bytes += bytes;
                state.items.push_back(StageMessage {
                    sequence_id,
                    bytes,
                    value,
                });
                self.inner.readable.notify_one();
                return Ok(());
            }

            state = self
                .inner
                .writable
                .wait(state)
                .expect("stage queue poisoned while waiting for capacity");
            if state.closed || state.cancelled {
                return Err(runtime_error("stage queue closed while producer waited"));
            }
        }
    }

    /// Dequeue the next item. `None`
    /// means the queue was closed and drained, or cancelled.
    pub fn recv(&self) -> RuntimeResult<Option<StageMessage<T>>> {
        let mut state = self.inner.state.lock().expect("stage queue poisoned");
        loop {
            if state.cancelled {
                return Ok(None);
            }
            if let Some(item) = state.items.pop_front() {
                state.bytes -= item.bytes;
                self.inner.writable.notify_all();
                return Ok(Some(item));
            }
            if state.closed {
                return Ok(None);
            }

            state = self
                .inner
                .readable
                .wait(state)
                .expect("stage queue poisoned while waiting for data");
            if state.cancelled {
                return Ok(None);
            }
        }
    }

    /// Stop accepting new work while allowing the consumer to drain queued
    /// items before `recv` returns `None`.
    pub fn close(&self) {
        let mut state = self.inner.state.lock().expect("stage queue poisoned");
        state.closed = true;
        self.inner.readable.notify_all();
        self.inner.writable.notify_all();
    }

    /// Drop queued values and wake blocked producers/consumers. Used during
    /// pipeline cancellation and early loader drop.
    pub fn cancel(&self) {
        let mut state = self.inner.state.lock().expect("stage queue poisoned");
        state.cancelled = true;
        state.closed = true;
        state.items.clear();
        state.bytes = 0;
        self.inner.readable.notify_all();
        self.inner.writable.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use crate::runtime::stage_queue::{BoundedStageQueue, StageQueueLimits};

    fn limits(items: usize, bytes: usize) -> StageQueueLimits {
        StageQueueLimits {
            max_items: items,
            max_bytes: bytes,
        }
    }

    #[test]
    fn queue_preserves_sequence_and_enforces_item_and_byte_budgets() {
        let queue = BoundedStageQueue::new(limits(1, 4)).unwrap();
        queue.send(4, "abcd", 4).unwrap();
        let received = queue.recv().unwrap();
        let received = received.unwrap();
        assert_eq!(received.sequence_id, 4);
        assert_eq!(received.value, "abcd");
        assert_eq!(received.bytes, 4);
        assert!(
            queue
                .send(5, "oversized", 5)
                .unwrap_err()
                .to_string()
                .contains("max_bytes")
        );
    }

    #[test]
    fn producer_waits_for_capacity_then_preserves_fifo_order() {
        let queue = BoundedStageQueue::new(limits(1, 8)).unwrap();
        queue.send(0, 0usize, 8).unwrap();
        let producer_queue = queue.clone();
        let (done_tx, done_rx) = mpsc::channel();
        let producer = std::thread::spawn(move || {
            let waited = producer_queue.send(1, 1usize, 8).unwrap();
            done_tx.send(waited).unwrap();
        });

        assert!(done_rx.recv_timeout(Duration::from_millis(30)).is_err());
        assert_eq!(queue.recv().unwrap().unwrap().sequence_id, 0);
        done_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(queue.recv().unwrap().unwrap().sequence_id, 1);
        producer.join().unwrap();
    }

    #[test]
    fn cancellation_unblocks_a_waiting_producer() {
        let queue = BoundedStageQueue::new(limits(1, 1)).unwrap();
        queue.send(0, (), 1).unwrap();
        let producer_queue = queue.clone();
        let (done_tx, done_rx) = mpsc::channel();
        let producer = std::thread::spawn(move || {
            done_tx
                .send(producer_queue.send(1, (), 1).is_err())
                .unwrap();
        });
        assert!(done_rx.recv_timeout(Duration::from_millis(30)).is_err());
        queue.cancel();
        assert!(done_rx.recv_timeout(Duration::from_secs(1)).unwrap());
        producer.join().unwrap();
        assert!(queue.recv().unwrap().is_none());
    }

    #[test]
    fn close_drains_items_then_reports_end_of_stream() {
        let queue = BoundedStageQueue::new(limits(2, 2)).unwrap();
        queue.send(9, 17, 1).unwrap();
        queue.close();
        assert_eq!(queue.recv().unwrap().unwrap().sequence_id, 9);
        assert!(queue.recv().unwrap().is_none());
        assert!(queue.send(10, 18, 1).is_err());
    }
}
