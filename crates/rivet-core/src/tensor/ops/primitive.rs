//! Logical call boundaries precede validation and device selection.
use super::{OpFamily, OpId, OpKind, OpSchema};
use crate::Result;
use std::cell::{Cell, RefCell};

/// Backend-independent operation declared once by define_ops!.
#[derive(Clone, Copy, Debug)]
pub struct Primitive {
    pub id: OpId,
    pub name: &'static str,
    /// Alternate lookup keys sharing this definition and execution binding.
    pub aliases: &'static [&'static str],
    pub family: OpFamily,
    pub kind: OpKind,
    pub schema: OpSchema,
    pub method: &'static str,
    pub(crate) infer_fn: super::infer::InferFn,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static CALLS: RefCell<Vec<OpId>> = const { RefCell::new(Vec::new()) };
}

/// Identifies a logical operation independently of its argument representation.
pub trait PrimitiveId {
    fn id(&self) -> OpId;
}

impl PrimitiveId for &Primitive {
    fn id(&self) -> OpId {
        self.id
    }
}

/// A typed execution contract. Inputs and parameters retain their native
/// borrows, including mutable generators and exclusive destinations.
pub trait PrimitiveOp<I, P>: PrimitiveId {
    type Output;

    /// Implementation invoked by [`bind`] after transform dispatch.
    fn eager(self, inputs: I, params: P) -> Result<Self::Output>;
}

/// Single dispatch point for named methods and registry calls.
#[inline]
pub fn bind<I, P, Op: PrimitiveOp<I, P>>(op: Op, inputs: I, params: P) -> Result<Op::Output> {
    #[cfg(test)]
    tests::observe(&op);
    if !ACTIVE.get() {
        return op.eager(inputs, params);
    }
    process(op, inputs, params)
}

// An eager implementation may call other public methods. Only its outer
// logical call belongs to this recording, including on error or unwind.
#[cold]
fn process<I, P, Op: PrimitiveOp<I, P>>(op: Op, inputs: I, params: P) -> Result<Op::Output> {
    struct Resume;
    impl Drop for Resume {
        fn drop(&mut self) {
            ACTIVE.set(true);
        }
    }
    ACTIVE.set(false);
    let _resume = Resume;
    CALLS.with_borrow_mut(|calls| calls.push(op.id()));
    op.eager(inputs, params)
}

struct Recording {
    active: bool,
    calls: Vec<OpId>,
}

impl Drop for Recording {
    fn drop(&mut self) {
        CALLS.set(std::mem::take(&mut self.calls));
        ACTIVE.set(self.active);
    }
}

impl Primitive {
    /// Run eagerly and collect attempted top-level primitive calls on this thread.
    /// Nested recordings are isolated. No tensor data or generator state is retained.
    pub fn record<R>(run: impl FnOnce() -> R) -> (R, Vec<OpId>) {
        let _outer = Recording {
            active: ACTIVE.replace(true),
            calls: CALLS.take(),
        };
        (run(), CALLS.take())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Device, OpParams, Tensor};

    // Primitive::record deliberately hides nested operations. Observe bind
    // itself to detect an adapter calling its own public wrapper again.
    thread_local! {
        static BINDINGS: RefCell<Option<Vec<OpId>>> = const { RefCell::new(None) };
    }

    pub(super) fn observe(op: &impl PrimitiveId) {
        BINDINGS.with_borrow_mut(|calls| {
            if let Some(calls) = calls {
                calls.push(op.id());
            }
        });
    }

    #[test]
    fn dynamic_adapters_do_not_rebind_the_operation() -> Result<()> {
        let x = Tensor::ones((2, 2), DType::F32, &Device::Cpu)?;
        for (id, inputs, params) in [
            (OpId::Transpose, vec![&x], OpParams::Dims(vec![0, 1])),
            (OpId::Square, vec![&x], OpParams::None),
            (OpId::Copy, vec![&x], OpParams::None),
            (OpId::IsFinite, vec![&x], OpParams::None),
            (OpId::Mul, vec![&x, &x], OpParams::None),
            (
                OpId::Zeros,
                vec![],
                OpParams::Factory {
                    shape: [2, 2].into(),
                    dtype: DType::F32,
                    device: Device::Cpu,
                },
            ),
        ] {
            BINDINGS.set(Some(Vec::new()));
            Tensor::apply(id, &inputs, &params)?;
            let calls = BINDINGS.take().expect("tracking binds");
            assert_eq!(calls.first(), Some(&id));
            assert_eq!(
                calls.iter().filter(|&&call| call == id).count(),
                1,
                "{calls:?}"
            );
            if id == OpId::Square {
                assert_eq!(calls, [OpId::Square, OpId::Mul]);
            }
        }
        Ok(())
    }
}
