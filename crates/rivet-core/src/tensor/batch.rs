//! Vectorization rules operate on physical values in the parent transform.

use crate::tensor::{
    Tensor, TensorRepr, TransformContext, TransformKind, ops::Eager, tracer::TraceValue,
};
use crate::{Error, Result};

mod rules;
#[derive(Debug)]
pub(super) struct BatchTracer {
    pub value: Tensor,
    pub dim: usize,
}

/// Static batching strategy of a built-in primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BatchKind {
    Elementwise,
    Broadcasting,
    View,
    Reduction,
    Reshape,
    Transpose,
    Slice,
    DynamicSlice,
    Matmul,
    Convolution,
    Pooling,
    Random,
    Gather,
    Scatter,
    Reverse,
    Pad,
    Unsupported,
}

impl BatchKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Elementwise => "elementwise",
            Self::Broadcasting => "broadcasting",
            Self::View => "view",
            Self::Reduction => "reduction",
            Self::Reshape => "reshape",
            Self::Transpose => "transpose",
            Self::Slice => "slice",
            Self::Matmul => "matmul",
            Self::Convolution => "convolution",
            Self::Pooling => "pooling",
            Self::Random => "random",
            Self::DynamicSlice => "dynamic_slice",
            Self::Gather => "gather",
            Self::Scatter => "scatter",
            Self::Reverse => "reverse",
            Self::Pad => "pad",
            Self::Unsupported => "unsupported",
        }
    }
}

impl Tensor {
    /// Hide one physical axis from the current Vmap frame. Each frame owns
    /// one batch size, including when a nested frame maps a different axis.
    pub fn as_batch_tracer(&self, dim: usize) -> Result<Self> {
        let frame = TransformContext::current().ok_or(Error::NoTransformScope)?;
        if frame.kind != TransformKind::Vmap || self.check_operand(Some(frame))? {
            return Err(Error::InvalidArgument {
                op: "as_batch_tracer",
                reason: "expected an unmapped value in a vmap scope",
            });
        }
        let mut dims = self.dims().to_vec();
        if dim >= dims.len() {
            return Err(Error::InvalidArgument {
                op: "as_batch_tracer",
                reason: "batch dimension out of range",
            });
        }
        TransformContext::check_batch_size(dims.remove(dim))?;
        let mut spec = self.spec().clone();
        spec.shape = dims.into();
        Ok(Self::from_trace(
            frame,
            spec,
            TraceValue::Batch(BatchTracer {
                value: self.clone(),
                dim,
            }),
        ))
    }

    /// Physical axis mapped by the current frame. Captured values are unmapped.
    pub fn batch_dim(&self) -> Option<usize> {
        if let TensorRepr::Tracer(t) = &self.0.repr
            && Some(t.frame) == TransformContext::current()
            && let TraceValue::Batch(batch) = &t.value
        {
            Some(batch.dim)
        } else {
            None
        }
    }
}

pub(crate) trait BatchRegistration {
    const BATCH_KIND: BatchKind;
}

pub(crate) trait BatchRule<I, P>: Eager<I, P> {
    fn apply_batch(self, _inputs: I, _params: P) -> Result<Self::Output> {
        Err(Error::InvalidArgument {
            op: self.id().name(),
            reason: "no batching rule registered for vmap",
        })
    }
}

/// Keep a shared physical axis when possible. Otherwise put the mapped
/// dimension first and protect it from trailing-axis broadcasting.
pub(crate) fn pointwise<const N: usize>(
    kind: BatchKind,
    inputs: [&Tensor; N],
    run: impl FnOnce([&Tensor; N]) -> Result<Tensor>,
) -> Result<Tensor> {
    let axes = inputs.map(Tensor::batch_dim);
    let rank = inputs.iter().map(|x| x.rank()).max().unwrap_or(0);
    let dim = axes
        .iter()
        .flatten()
        .next()
        .copied()
        .ok_or(Error::NoTransformScope)?;
    let same_rank = inputs.iter().all(|x| x.rank() == rank);
    if kind == BatchKind::Elementwise && !same_rank {
        return Err(Error::InvalidArgument {
            op: "vmap",
            reason: "elementwise operands must have matching logical ranks",
        });
    }
    if axes.iter().all(|d| *d == Some(dim)) && same_rank {
        let mut values = inputs;
        for x in &mut values {
            *x = x.primal()?;
        }
        let y = TransformContext::with_parent(|| run(values))?;
        return y.as_batch_tracer(dim);
    }
    let broadcast_rank = (kind == BatchKind::Broadcasting).then_some(rank + 1);
    rules::aligned(&inputs, broadcast_rank, |values| {
        run(std::array::from_fn(|i| &values[i]))
    })
}

// Generate a concrete parent bind so the compiler checks the native
// parameter and input types without a recursive PrimitiveOp trait bound.
macro_rules! register {
    ($id:ident $arity:tt []) => {
        impl $crate::tensor::batch::BatchRegistration for $crate::primitives::$id {
            const BATCH_KIND: $crate::BatchKind = $crate::BatchKind::Unsupported;
        }
        impl<I,P> $crate::tensor::batch::BatchRule<I,P> for $crate::primitives::$id
        where Self: $crate::tensor::ops::Eager<I,P> {}
    };
    ($id:ident ($n:literal) [Elementwise]) => {
        $crate::tensor::batch::register!(@impl $id $n Elementwise [] ());
    };
    ($id:ident ($n:literal) [Broadcasting]) => {
        $crate::tensor::batch::register!(@impl $id $n Broadcasting [] ());
    };
    ($id:ident $arity:tt [$kind:ident]) => {
        impl $crate::tensor::batch::BatchRegistration for $crate::primitives::$id {
            const BATCH_KIND: $crate::BatchKind = $crate::BatchKind::$kind;
        }
    };
    ($id:ident ($n:literal) [$kind:ident scalar]) => {
        $crate::tensor::batch::register!(@impl $id $n $kind [T] T);
    };
    ($id:ident ($n:literal) [$kind:ident scalars]) => {
        $crate::tensor::batch::register!(@impl $id $n $kind [T] (T,T));
    };
    ($id:ident ($n:literal) [$kind:ident $ty:ty]) => {
        $crate::tensor::batch::register!(@impl $id $n $kind [] $ty);
    };
    (@impl $id:ident $n:literal $kind:ident [$($t:ident)?] $param:ty) => {
        impl $crate::tensor::batch::BatchRegistration for $crate::primitives::$id {
            const BATCH_KIND: $crate::BatchKind = $crate::BatchKind::$kind;
        }
        impl $(<$t: $crate::TensorElement>)? $crate::tensor::batch::BatchRule<[&$crate::Tensor;$n],$param> for $crate::primitives::$id {
            fn apply_batch(self, inputs:[&$crate::Tensor;$n], params:$param) -> $crate::Result<$crate::Tensor> {
                $crate::tensor::batch::pointwise($crate::BatchKind::$kind, inputs, |xs| $crate::bind(self, xs, params))
            }
        }
    };
}
pub(crate) use register;

// Axis alignment inside a nested vmap is itself traced by the parent.
// Canonicalize its batch dimension before applying the logical view.
fn view(x: &Tensor, run: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let dim = x.batch_dim().ok_or(Error::NoTransformScope)?;
    let value = x.primal()?;
    TransformContext::with_parent(|| run(&super::vmap::move_axis(value, dim, 0)?))?
        .as_batch_tracer(0)
}

impl BatchRule<[&Tensor; 1], &[usize]> for crate::primitives::Permute {
    fn apply_batch(self, [x]: [&Tensor; 1], dims: &[usize]) -> Result<Tensor> {
        let mut axes = vec![0];
        for &dim in dims {
            if dim >= x.rank() {
                return Err(Error::InvalidArgument {
                    op: "permute",
                    reason: "axis out of range",
                });
            }
            axes.push(dim + 1);
        }
        view(x, |v| v.permute(&axes))
    }
}

impl BatchRule<[&Tensor; 1], usize> for crate::primitives::Unsqueeze {
    fn apply_batch(self, [x]: [&Tensor; 1], dim: usize) -> Result<Tensor> {
        if dim > x.rank() {
            return Err(Error::InvalidArgument {
                op: "unsqueeze",
                reason: "axis out of range",
            });
        }
        view(x, |v| v.unsqueeze(dim + 1))
    }
}

impl<S: Into<crate::Shape>> BatchRule<[&Tensor; 1], S> for crate::primitives::BroadcastAs {
    fn apply_batch(self, [x]: [&Tensor; 1], shape: S) -> Result<Tensor> {
        let shape = shape.into();
        if shape.rank() < x.rank() {
            return Err(Error::InvalidArgument {
                op: "broadcast_as",
                reason: "cannot reduce rank",
            });
        }
        view(x, |v| {
            let mut target = vec![v.dims()[0]];
            target.extend_from_slice(shape.dims());
            let mut value = v.clone();
            while value.rank() < target.len() {
                value = value.unsqueeze(1)?;
            }
            value.broadcast_as(target)
        })
    }
}
