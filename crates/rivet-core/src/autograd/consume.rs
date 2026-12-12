//! Reserve only explicit roots. A failed traversal never consumes a record.
//! A non-consuming traversal may overlap other non-consuming traversals.
use super::{AutogradError, AutogradErrorKind, Output};
use crate::{Error, Result};
use std::sync::atomic::{AtomicUsize, Ordering};

const READY: usize = 0;
const RUNNING: usize = usize::MAX - 1;
const CONSUMED: usize = usize::MAX;

struct Reservation<'a> {
    state: &'a AtomicUsize,
    retain: bool,
    committed: bool,
}

impl<'a> Reservation<'a> {
    fn acquire(output: &'a Output, op: &'static str, retain: bool) -> Result<Self> {
        let node = output.root.as_ref().ok_or_else(|| {
            Error::Autograd(AutogradError {
                kind: AutogradErrorKind::NoGraph,
                op,
                dtype: output.dtype,
                reason: "output has no gradient history".into(),
            })
        })?;
        let state = &node.extras().backward;
        // Intermediate counts represent read leases. An exclusive call
        // cannot race a reader or a successful earlier consumption.
        let acquired = if retain {
            state.try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                if n < RUNNING - 1 { Some(n + 1) } else { None }
            })
        } else {
            state.compare_exchange(READY, RUNNING, Ordering::AcqRel, Ordering::Acquire)
        };
        if let Err(status) = acquired {
            let (kind, reason) = if status == CONSUMED {
                (
                    AutogradErrorKind::Consumed,
                    "output record was consumed by a successful backward",
                )
            } else {
                (
                    AutogradErrorKind::BackwardInProgress,
                    "output is already participating in a backward call",
                )
            };
            return Err(Error::Autograd(AutogradError {
                kind,
                op,
                dtype: output.dtype,
                reason: format!("root {:?}: {reason}", node.id).into(),
            }));
        }
        Ok(Self {
            state,
            retain,
            committed: false,
        })
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if self.retain {
            self.state.fetch_sub(1, Ordering::Release);
        } else {
            self.state.store(
                if self.committed { CONSUMED } else { READY },
                Ordering::Release,
            );
        }
    }
}

pub(super) fn transaction<T>(
    outputs: &[Output],
    op: &'static str,
    retain: bool,
    execute: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let [output] = outputs {
        let mut root = Reservation::acquire(output, op, retain)?;
        let value = execute()?;
        root.committed = true;
        return Ok(value);
    }
    let mut unique = outputs.iter().collect::<Vec<_>>();
    let id = |o: &&Output| o.root.as_ref().map(|node| node.id);
    unique.sort_unstable_by_key(id);
    unique.dedup_by_key(|o| id(o));
    let mut roots = unique
        .into_iter()
        .map(|o| Reservation::acquire(o, op, retain))
        .collect::<Result<Vec<_>>>()?;
    // The execution still sees repeated root positions and every seed.
    let value = execute()?;
    for root in &mut roots {
        root.committed = true;
    }
    Ok(value)
}
