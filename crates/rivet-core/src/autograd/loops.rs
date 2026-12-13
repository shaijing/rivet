//! Bounded eager loops. The executed body operations form the ordinary
//! differentiable tape. A pullback traverses that tape and does not call
//! the condition or body again. The tape can grow with the step count.
use super::{no_grad, tracing_ir};
use crate::{DType, Error, Result, Tensor};

/// A signed host index or a rank-zero integer tensor evaluated at entry.
#[derive(Clone, Debug)]
pub enum LoopBound {
    Index(i64),
    Tensor(Tensor),
}

impl From<i64> for LoopBound {
    fn from(index: i64) -> Self {
        Self::Index(index)
    }
}

impl From<Tensor> for LoopBound {
    fn from(t: Tensor) -> Self {
        Self::Tensor(t)
    }
}

impl From<&Tensor> for LoopBound {
    fn from(t: &Tensor) -> Self {
        Self::Tensor(t.clone())
    }
}

impl LoopBound {
    fn read(self) -> Result<i64> {
        let t = match self {
            Self::Index(i) => return Ok(i),
            Self::Tensor(t) => t,
        };
        if t.rank() != 0 || !t.dtype().is_int() {
            return Err(Error::InvalidArgument {
                op: "fori_loop",
                reason: "expected a rank-zero integer tensor bound",
            });
        }
        t.to_dtype(DType::I64)?.to_scalar::<i64>()
    }
}

fn eager(op: &'static str) -> Result<()> {
    if tracing_ir() {
        return Err(Error::InvalidArgument {
            op,
            reason: "cannot execute an eager dynamic loop during SSA tracing",
        });
    }
    Ok(())
}

fn check_carry(op: &'static str, initial: &Tensor, next: &Tensor) -> Result<()> {
    if next.shape() != initial.shape() {
        return Err(Error::InvalidArgument {
            op,
            reason: "loop body changed the carry shape",
        });
    }
    if next.dtype() != initial.dtype() {
        return Err(Error::InvalidArgument {
            op,
            reason: "loop body changed the carry dtype",
        });
    }
    if !next.device().same_device(initial.device()) {
        return Err(Error::InvalidArgument {
            op,
            reason: "loop body changed the carry device",
        });
    }
    Ok(())
}

/// Apply `body(i, carry)` for each integer in `lower..upper`.
///
/// Both bounds are evaluated once. An empty range returns the initial
/// value. A range exceeding `max_steps` fails before the first callback.
/// The carry must retain its shape, dtype and device. Forward and reverse
/// transforms differentiate the executed operations, never the bounds.
pub fn dynamic_fori_loop(
    lower: impl Into<LoopBound>,
    upper: impl Into<LoopBound>,
    mut body: impl FnMut(i64, &Tensor) -> Result<Tensor>,
    init: &Tensor,
    max_steps: usize,
) -> Result<Tensor> {
    eager("fori_loop")?;
    let lower = lower.into().read()?;
    let upper = upper.into().read()?;
    if upper > lower && upper.abs_diff(lower) > max_steps as u64 {
        return Err(Error::InvalidArgument {
            op: "fori_loop",
            reason: "iteration count exceeds max_steps",
        });
    }
    let mut carry = init.clone();
    for i in lower..upper {
        let next = body(i, &carry)?;
        check_carry("fori_loop", init, &next)?;
        carry = next;
    }
    Ok(carry)
}

/// Run an eager loop with an optional step budget. Pass None for an unbounded tape.
///
/// The predicate sees a detached carry with recording disabled. The body
/// must retain its shape, dtype and device. A true predicate after the
/// last allowed update returns an error, never a truncated result. Both
/// JVP and VJP follow the path chosen at the evaluation point. Derivatives
/// at predicate boundaries can differ from limits on neighboring paths.
pub fn while_loop(
    mut cond: impl FnMut(&Tensor) -> Result<bool>,
    mut body: impl FnMut(&Tensor) -> Result<Tensor>,
    init: &Tensor,
    max_steps: impl Into<Option<usize>>,
) -> Result<Tensor> {
    let max_steps = max_steps.into().unwrap_or(usize::MAX);
    eager("while_loop")?;
    let mut carry = init.clone();
    let mut steps = 0;
    while no_grad(|| cond(&carry.detach()))? {
        if steps == max_steps {
            return Err(Error::InvalidArgument {
                op: "while_loop",
                reason: "condition remained true after max_steps updates",
            });
        }
        let next = body(&carry)?;
        check_carry("while_loop", init, &next)?;
        carry = next;
        steps += 1;
    }
    Ok(carry)
}
