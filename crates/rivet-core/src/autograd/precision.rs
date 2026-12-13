//! Autocast uses low-precision product operands with F32 training
//! results and master gradients. Ordinary F64 programs are unaffected.
use super::{
    VjpRule,
    graph::{Node, NodeKind, SavedTensor},
    rules::sum_to_shape,
};
use crate::{CpuStorageRef, DType, Error, Result, Shape, Tensor};
use half::{bf16, f16};
use std::{cell::Cell, marker::PhantomData, rc::Rc, sync::Arc};

/// Select F16 or BF16 operand storage for the current autocast region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixedPrecision(DType);

impl MixedPrecision {
    pub fn new(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F16 | DType::BF16 => Ok(Self(dtype)),
            _ => Err(Error::InvalidArgument {
                op: "autocast",
                reason: "compute dtype must be float16 or bfloat16",
            }),
        }
    }
    pub fn compute_dtype(self) -> DType {
        self.0
    }
    pub fn output_dtype(self) -> DType {
        DType::F32
    }
    pub fn reduction_dtype(self) -> DType {
        DType::F32
    }
    pub fn gradient_dtype(self) -> DType {
        DType::F32
    }

    /// Widen F16/BF16 data to the F32 input space used by functional
    /// transforms in autocast. Already full-precision tensors retain their
    /// identity and any outer history. This never creates a gradient slot.
    pub fn promote_input(self, input: &Tensor) -> Result<Tensor> {
        match input.dtype() {
            DType::F16 | DType::BF16 | DType::F32 | DType::F64 => full(input),
            dtype => Err(Error::UnsupportedDTypeForOp {
                op: "promote_input",
                dtype,
            }),
        }
    }

    /// Start an independent leaf, promoting low-precision source data to
    /// F32. F64 inputs remain F64, including their gradient slots.
    pub fn master_parameter(self, input: &Tensor) -> Result<Tensor> {
        match input.dtype() {
            DType::F16 | DType::BF16 => input.require_grad_f32(),
            DType::F32 | DType::F64 => input.detach().require_grad(),
            dtype => Err(Error::UnsupportedDTypeForOp {
                op: "master_parameter",
                dtype,
            }),
        }
    }

    /// Return an explicitly detached low-precision value for storage.
    pub fn compute_copy(self, input: &Tensor) -> Result<Tensor> {
        if !input.dtype().is_float() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "compute_copy",
                dtype: input.dtype(),
            });
        }
        if input.device().is_cpu()
            && let Some((start, end)) = input.layout().contiguous_offsets()
            && input.dtype() == DType::F32
        {
            return input.with_cpu_storage_inner(|storage, _| {
                let CpuStorageRef::F32(data) = storage else {
                    unreachable!()
                };
                let values = data[start..end].iter().copied();
                match self.0 {
                    DType::F16 => Tensor::from_exact_iter(
                        values.map(f16::from_f32),
                        input.shape(),
                        input.device(),
                    ),
                    DType::BF16 => Tensor::from_exact_iter(
                        values.map(bf16::from_f32),
                        input.shape(),
                        input.device(),
                    ),
                    _ => unreachable!("validated mixed precision"),
                }
            });
        }
        if input.requires_grad() {
            input.detach().to_dtype(self.0)
        } else {
            input.to_dtype(self.0)
        }
    }
}

thread_local! {
    static POLICY:Cell<Option<MixedPrecision>>=const{Cell::new(None)};
}

/// The current thread's policy. None selects standard dtype propagation.
#[inline]
pub fn current_autocast() -> Option<MixedPrecision> {
    POLICY.get()
}

/// Scope guard for autocast. Drop nested guards in reverse order on the
/// thread that created them. Passing None temporarily disables autocast.
#[must_use]
pub struct AutocastGuard {
    previous: Option<MixedPrecision>,
    thread: PhantomData<Rc<()>>,
}
impl AutocastGuard {
    pub fn new(policy: Option<MixedPrecision>) -> Self {
        Self {
            previous: POLICY.replace(policy),
            thread: PhantomData,
        }
    }
}
impl Drop for AutocastGuard {
    fn drop(&mut self) {
        POLICY.set(self.previous);
    }
}

/// Run a closure with a mixed-precision policy. The previous policy is
/// restored even on early return or panic.
///
/// ```
/// use rivet_core::{DType, Device, Tensor, autograd::{MixedPrecision, autocast}};
/// let policy = MixedPrecision::new(DType::BF16)?;
/// let x = Tensor::ones([2, 3], DType::F32, &Device::Cpu)?;
/// let w = policy.master_parameter(&Tensor::ones([3, 1], DType::F32, &Device::Cpu)?)?;
/// let y = autocast(policy, || x.matmul(&w))?;
/// y.sum_all()?.backward()?;
/// assert_eq!(w.grad()?.unwrap().to_vec::<f32>()?, [2.; 3]);
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn autocast<R>(policy: MixedPrecision, f: impl FnOnce() -> R) -> R {
    let _guard = AutocastGuard::new(Some(policy));
    f()
}

#[inline]
pub(crate) fn promote(t: &Tensor) -> bool {
    matches!(t.dtype(), DType::F16 | DType::BF16) && current_autocast().is_some()
}

// Metadata for basis construction and allocation limits, without widening
// the input twice. This is also the required direction and cotangent dtype.
#[inline]
pub(super) fn transform_dtype(t: &Tensor) -> DType {
    if promote(t) { DType::F32 } else { t.dtype() }
}

#[inline]
pub(crate) fn promote_pair(a: &Tensor, b: &Tensor) -> bool {
    (promote(a) || promote(b)) && eligible(a) && eligible(b)
}

#[inline]
pub(crate) fn pair(a: &Tensor, b: &Tensor) -> Option<MixedPrecision> {
    current_autocast().filter(|_| eligible(a) && eligible(b))
}

#[inline]
pub(crate) fn eligible(t: &Tensor) -> bool {
    matches!(t.dtype(), DType::F32 | DType::F16 | DType::BF16)
}

pub(crate) fn full(t: &Tensor) -> Result<Tensor> {
    if !matches!(t.dtype(), DType::F16 | DType::BF16) {
        return Ok(t.clone());
    }
    if t.device().is_cuda() {
        return t.to_dtype(DType::F32);
    }
    let Some((start, end)) = t.layout().contiguous_offsets() else {
        return t.to_dtype(DType::F32);
    };
    t.with_cpu_storage_inner(|storage, _| match storage {
        CpuStorageRef::F16(data) => Tensor::from_exact_iter(
            data[start..end].iter().map(|x| x.to_f32()),
            t.shape(),
            t.device(),
        ),
        CpuStorageRef::BF16(data) => Tensor::from_exact_iter(
            data[start..end].iter().map(|x| x.to_f32()),
            t.shape(),
            t.device(),
        ),
        _ => unreachable!("low-precision operand"),
    })
}

impl MixedPrecision {
    // Fused CPU operators accept only full precision. Use rounded operands
    // in their existing kernels, retaining the derivative of the cast.
    pub(crate) fn rounded(self, t: &Tensor) -> Result<Tensor> {
        let f32_value = if t.device().is_cpu()
            && let Some((start, end)) = t.layout().contiguous_offsets()
            && t.dtype() == DType::F32
        {
            t.with_cpu_storage_inner(|storage, _| {
                let CpuStorageRef::F32(data) = storage else {
                    unreachable!()
                };
                let values = data[start..end].iter().copied();
                match self.0 {
                    DType::F16 => Tensor::from_exact_iter(
                        values.map(|x| f16::from_f32(x).to_f32()),
                        t.shape(),
                        t.device(),
                    ),
                    DType::BF16 => Tensor::from_exact_iter(
                        values.map(|x| bf16::from_f32(x).to_f32()),
                        t.shape(),
                        t.device(),
                    ),
                    _ => unreachable!("validated mixed precision"),
                }
            })?
        } else {
            full(&self.compute_copy(t)?)?
        };
        f32_value.record([t], || Ok(VjpRule::Scale(1.)))
    }

    pub(crate) fn product(self, a: &Tensor, b: &Tensor, op: Product) -> Result<Tensor> {
        let _guard = AutocastGuard::new(None);
        let qa = self.compute_copy(a)?;
        let qb = if a.id() == b.id() {
            qa.clone()
        } else {
            self.compute_copy(b)?
        };
        // BF16 and deep F16 products use a full F32 accumulation.
        // Round the output once in the same pass that materializes F32.
        let value = if !matches!(op, Product::Dot)
            && (self.0 == DType::BF16
                || qa.dims().last().copied().unwrap_or(0)
                    > crate::cpu_backend::matmul::F16_FULL_ACCUMULATION_DEPTH)
        {
            let a = full(&qa)?;
            let b = if qa.id() == qb.id() {
                a.clone()
            } else {
                full(&qb)?
            };
            let y = if matches!(op, Product::Matrix) {
                a.matmul(&b)?
            } else {
                a.broadcast_matmul(&b)?
            };
            self.rounded(&y)?
        } else {
            let output = match op {
                Product::Dot => qa.dot(&qb)?,
                Product::Matrix => qa.matmul(&qb)?,
                Product::Batched => qa.broadcast_matmul(&qb)?,
            };
            full(&output)?
        };
        value.record([a, b], || {
            let lhs = b
                .requires_grad()
                .then(|| qa.save_value(op.name()))
                .transpose()?;
            let rhs = if a.id() == b.id() {
                lhs.clone()
            } else {
                a.requires_grad()
                    .then(|| qb.save_value(op.name()))
                    .transpose()?
            };
            let shapes = matches!(op, Product::Batched)
                .then(|| Box::new([a.shape().clone(), b.shape().clone()]));
            Ok(VjpRule::Mixed(MixedRule {
                lhs,
                rhs,
                op,
                shapes,
            }))
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Product {
    Dot,
    Matrix,
    Batched,
}

impl Product {
    fn name(self) -> &'static str {
        match self {
            Self::Dot => "autocast_dot",
            Self::Matrix => "autocast_matmul",
            Self::Batched => "autocast_broadcast_matmul",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MixedRule {
    op: Product,
    lhs: Option<Arc<SavedTensor>>,
    rhs: Option<Arc<SavedTensor>>,
    shapes: Option<Box<[Shape; 2]>>,
}

impl MixedRule {
    pub(super) fn inspection(&self) -> (&'static str, usize) {
        (
            self.op.name(),
            super::inspection::saved_bytes([self.lhs.as_deref(), self.rhs.as_deref()]),
        )
    }
    fn opposite(&self, node: &Node, position: usize) -> Result<Tensor> {
        let saved = if position == 0 { &self.rhs } else { &self.lhs };
        let value = full(&Tensor::from_saved(
            saved.as_deref().expect("opposite rounded operand"),
        )?)?;
        let NodeKind::Op { inputs, .. } = &node.kind else {
            unreachable!()
        };
        // Reattach the outer F32 input only after widening its snapshot.
        Ok(match node.project_operand(&inputs[1 - position]) {
            Some(edge) => value.with_history(Some(edge)),
            None => value,
        })
    }

    pub(super) fn push(&self, node: &Node, position: usize, direction: &Tensor) -> Result<Tensor> {
        let other = self.opposite(node, position)?;
        let (lhs, rhs) = if position == 0 {
            (direction, &other)
        } else {
            (&other, direction)
        };
        match self.op {
            Product::Dot => lhs.dot(rhs),
            Product::Matrix => lhs.matmul(rhs),
            Product::Batched => lhs.broadcast_matmul(rhs),
        }
    }

    pub(super) fn apply(&self, node: &Node, position: usize, grad: &Tensor) -> Result<Tensor> {
        let other = self.opposite(node, position)?;
        if matches!(self.op, Product::Dot) {
            return grad.broadcast_mul(&other);
        }
        let raw = if position == 0 {
            grad.broadcast_matmul(&other.t()?)?
        } else {
            other.t()?.broadcast_matmul(grad)?
        };
        match &self.shapes {
            Some(shapes) => sum_to_shape(&raw, &shapes[position]),
            None => Ok(raw),
        }
    }
}
