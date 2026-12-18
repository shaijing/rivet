//! Logical calls bind typed operands before device selection.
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
    tests::observe::<I, P, Op>(&op);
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
    // A malformed dynamic call can fail before reaching typed bind. Preserve
    // record()'s attempted-call semantics without recording successful calls twice.
    #[inline]
    pub(super) fn decode<R>(&self, run: impl FnOnce() -> Result<R>) -> Result<R> {
        if !ACTIVE.get() {
            return run();
        }
        let before = CALLS.with_borrow(Vec::len);
        let result = run();
        if result.is_err() {
            CALLS.with_borrow_mut(|calls| {
                if calls.len() == before {
                    calls.push(self.id);
                }
            });
        }
        result
    }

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
    #[derive(Debug, PartialEq, Eq)]
    struct BoundCall {
        id: OpId,
        signature: &'static str,
    }

    thread_local! {
        static BINDINGS: RefCell<Option<Vec<BoundCall>>> = const { RefCell::new(None) };
    }

    pub(super) fn observe<I, P, Op: PrimitiveOp<I, P>>(op: &Op) {
        BINDINGS.with_borrow_mut(|calls| {
            if let Some(calls) = calls {
                calls.push(BoundCall {
                    id: op.id(),
                    signature: std::any::type_name::<(Op, I, P, Op::Output)>(),
                });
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
            let calls: Vec<_> = BINDINGS
                .take()
                .expect("tracking binds")
                .into_iter()
                .map(|c| c.id)
                .collect();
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

    #[test]
    fn dynamic_calls_bind_the_same_typed_operands_as_named_calls() -> Result<()> {
        use crate::{ExclusiveOperand, ExclusiveTensor, Generator, OpScalar};

        fn capture(run: impl FnOnce() -> Result<()>) -> Result<Vec<BoundCall>> {
            BINDINGS.set(Some(Vec::new()));
            run()?;
            Ok(BINDINGS.take().expect("tracking binds"))
        }

        let x = Tensor::ones((2, 2), DType::F32, &Device::Cpu)?;
        let mut named_rng = Generator::new(11);
        let mut dynamic_rng = named_rng.clone();
        let mut a = ExclusiveTensor::copy_from_tensor(&x)?;
        let mut b = ExclusiveTensor::copy_from_tensor(&x)?;
        let named = capture(|| {
            x.mul(&x)?;
            x.mul_scalar(3f32)?;
            x.transpose(0, 1)?;
            x.sum(1)?;
            x.sort(1, false)?;
            x.addmm(&x, &x, 2., 1.)?;
            Tensor::stack(&[&x, &x], 2)?;
            Tensor::zeros(x.shape(), DType::F32, &Device::Cpu)?;
            x.rand_like(&mut named_rng)?;
            a.axpy(3., &x)
        })?;
        let dynamic = capture(|| {
            Tensor::apply(OpId::Mul, &[&x, &x], &OpParams::None)?;
            Tensor::apply(OpId::MulScalar, &[&x], &OpParams::Scalar(OpScalar::F32(3.)))?;
            Tensor::apply(OpId::Transpose, &[&x], &OpParams::Dims(vec![0, -1]))?;
            Tensor::apply(OpId::Sum, &[&x], &OpParams::Dim(-1))?;
            Tensor::apply(
                OpId::Sort,
                &[&x],
                &OpParams::Sort {
                    dim: -1,
                    descending: false,
                },
            )?;
            Tensor::apply(
                OpId::Addmm,
                &[&x, &x, &x],
                &OpParams::Coefficients {
                    alpha: 2.,
                    beta: 1.,
                },
            )?;
            Tensor::apply(OpId::Stack, &[&x, &x], &OpParams::Dim(-1))?;
            Tensor::apply(
                OpId::Zeros,
                &[],
                &OpParams::Factory {
                    shape: x.shape().clone(),
                    dtype: DType::F32,
                    device: Device::Cpu,
                },
            )?;
            Tensor::apply_with_rng(OpId::RandLike, &[&x], &OpParams::None, &mut dynamic_rng)?;
            b.apply(
                OpId::Axpy,
                ExclusiveOperand::Read(&[&x]),
                &OpParams::Alpha(3.),
            )
        })?;
        assert_eq!(dynamic, named);
        assert_eq!(named_rng.state(), dynamic_rng.state());
        assert_eq!(
            a.into_tensor().to_vec::<f32>()?,
            b.into_tensor().to_vec::<f32>()?
        );
        Ok(())
    }
}
