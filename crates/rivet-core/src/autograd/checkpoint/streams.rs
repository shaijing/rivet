//! Record generator state at each sampling site, not each tensor element.
//! A replay owns its cursor and never rewinds an externally shared RNG.
use super::super::vmap::randomness;
use crate::{Error, Result};
use std::{cell::RefCell, mem::DropGuard, sync::Arc};

type Draw = (&'static str, u64);
pub(super) type Trace = Arc<[Draw]>;

struct Replay {
    trace: Trace,
    position: usize,
    invalid: bool,
}

thread_local! {
    static RECORD: RefCell<Option<Vec<Draw>>> = const {RefCell::new(None)};
    static REPLAY: RefCell<Option<Replay>> = const {RefCell::new(None)};
}

fn mismatch() -> Error {
    Error::InvalidArgument {
        op: "checkpoint",
        reason: "random sampling calls must match the original forward pass",
    }
}

pub(super) fn record<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, Trace)> {
    let _sampling = randomness::enable();
    let _restore = DropGuard::new(RECORD.replace(Some(Vec::new())), |old| {
        RECORD.set(old);
    });
    let value = f()?;
    let draws = RECORD.take().expect("active recording");
    Ok((value, draws.into()))
}

pub(super) fn replay<T>(trace: &Trace, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let _sampling = randomness::enable();
    let state = Replay {
        trace: trace.clone(),
        position: 0,
        invalid: false,
    };
    let _restore = DropGuard::new(REPLAY.replace(Some(state)), |old| {
        REPLAY.set(old);
    });
    let value = f()?;
    let state = REPLAY.take().expect("active replay");
    if state.invalid || state.position != trace.len() {
        return Err(mismatch());
    }
    Ok(value)
}

pub(crate) fn capture(op: &'static str, state: u64) {
    RECORD.with_borrow_mut(|r| {
        if let Some(log) = r {
            log.push((op, state));
        }
    });
}

pub(crate) fn next(op: &'static str) -> Result<Option<u64>> {
    REPLAY.with_borrow_mut(|r| {
        let Some(replay) = r else { return Ok(None) };
        let event = replay.trace.get(replay.position);
        replay.position = replay.position.wrapping_add(1);
        match event {
            Some(&(kind, state)) if op == kind => Ok(Some(state)),
            _ => {
                replay.invalid = true;
                Err(mismatch())
            }
        }
    })
}

pub(crate) fn failed_word() -> Option<u64> {
    REPLAY.with_borrow(|r| {
        r.as_ref()
            .map(|s| crate::random::mix_u64(s.position as u64))
    })
}
