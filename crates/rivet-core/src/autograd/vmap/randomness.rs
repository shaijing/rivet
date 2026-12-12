//! A local trace stores only the start of each sampling operation in the
//! first lane. Nested maps replay or split streams in outer-to-inner order.
use super::{VmapRandomness, invalid};
use crate::autograd::checkpoint::streams;
use crate::{Generator, Result};
use std::cell::{Cell, RefCell};

struct Frame {
    policy: VmapRandomness,
    empty: bool,
    lane: usize,
    cursor: usize,
    draws: Vec<(&'static str, u64)>,
    failure: Option<&'static str>,
}

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static STACK: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
}

#[inline]
pub(crate) fn active() -> bool {
    ENABLED.get()
}

pub(crate) fn enable() -> impl Drop {
    std::mem::DropGuard::new(ENABLED.replace(true), |flag| ENABLED.set(flag))
}

pub(super) fn enter(policy: VmapRandomness, empty: bool) -> impl Drop {
    STACK.with_borrow_mut(|frames| {
        frames.push(Frame {
            policy,
            empty,
            lane: 0,
            cursor: 0,
            draws: Vec::new(),
            failure: None,
        })
    });
    let previous = ENABLED.replace(true);
    std::mem::DropGuard::new(previous, |flag| {
        ENABLED.set(flag);
        STACK.with_borrow_mut(|frames| {
            frames.pop();
        });
    })
}

pub(super) fn start(lane: usize) {
    STACK.with_borrow_mut(|frames| {
        let frame = frames.last_mut().expect("vmap scope");
        frame.lane = lane;
        frame.cursor = 0;
    });
}

const UNMATCHED: &str = "random operations must match across vmap lanes";
const FORBIDDEN: &str = "random operation inside vmap with randomness='error'";

pub(super) fn finish() -> Result<()> {
    STACK.with_borrow(|frames| {
        let frame = frames.last().expect("vmap scope");
        if let Some(reason) = frame.failure {
            return Err(invalid(reason));
        }
        if frame.cursor != frame.draws.len() {
            return Err(invalid(UNMATCHED));
        }
        Ok(())
    })
}

pub(crate) fn sample<R>(
    rng: &mut Generator,
    op: &'static str,
    f: impl FnOnce(&mut Generator) -> Result<R>,
) -> Result<R> {
    let mut local = rng.clone();
    let mut commit = true;
    let mut split = false;
    if let Some(state) = streams::next(op)? {
        // A checkpoint already captured the selected stream for this
        // logical lane. Replaying must not advance a parent vmap cursor.
        local.set_state(state);
        commit = false;
    } else {
        STACK.with_borrow_mut(|frames| -> Result<()> {
            for frame in frames {
                if frame.policy == VmapRandomness::Error {
                    frame.failure = Some(FORBIDDEN);
                    return Err(invalid(FORBIDDEN));
                }
                commit &= frame.lane == 0 && !frame.empty;
                if frame.lane == 0 {
                    frame.draws.push((op, local.state()));
                } else if let Some(&(kind, state)) = frame.draws.get(frame.cursor)
                    && kind == op
                {
                    local.set_state(state);
                } else {
                    frame.failure = Some(UNMATCHED);
                    return Err(invalid(UNMATCHED));
                }
                frame.cursor += 1;
                if frame.policy == VmapRandomness::Different {
                    local = local.fork(frame.lane as u64);
                    split = true;
                }
            }
            Ok(())
        })?;
    }
    streams::capture(op, local.state());
    // The sampling kernel draws freely from its private generator. It does
    // not create a per-element trace or recursively invoke this interceptor.
    let _restore = std::mem::DropGuard::new(ENABLED.replace(false), |flag| ENABLED.set(flag));
    let result = f(&mut local)?;
    if commit {
        if split {
            rng.next_u64();
        } else {
            *rng = local;
        }
    }
    Ok(result)
}

// Raw next_u64 is infallible. Report a forbidden draw at the end of the
// callback and supply a throwaway stream so rejection sampling terminates.
pub(crate) fn word(rng: &mut Generator) -> u64 {
    sample(rng, "next_u64", |g| Ok(g.next_u64())).unwrap_or_else(|_| {
        if let Some(word) = streams::failed_word() {
            return word;
        }
        STACK.with_borrow_mut(|frames| {
            let frame = frames.last_mut().expect("vmap scope");
            frame.cursor = frame.cursor.wrapping_add(1);
            crate::random::mix_u64(frame.cursor as u64)
        })
    })
}

/// Pure abstract traces must never freeze a stateful generator draw.
pub(in crate::autograd) fn pure_trace<T, E>(
    f: impl FnOnce() -> std::result::Result<T, E>,
) -> std::result::Result<T, crate::autograd::TransformError<E>> {
    let _scope = enter(VmapRandomness::Error, false);
    let result = f().map_err(crate::autograd::TransformError::Callback)?;
    finish().map_err(|_| crate::Error::InvalidArgument {
        op: "make_ir",
        reason: "stateful random draw inside a pure trace",
    })?;
    Ok(result)
}
