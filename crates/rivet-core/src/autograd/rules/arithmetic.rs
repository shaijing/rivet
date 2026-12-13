//! Elementwise reverse rules. Broadcasting is a separate view operation,
//! so the binary rules always receive inputs of the same logical shape.
mod scaled;
use super::{Context, cast};
use crate::autograd::{VjpRule, graph::SavedTensor};
use crate::cpu_backend::math::FloatElement;
use crate::{DType, Error, Result, Shape, Tensor, WithDType};
use scaled::Partial;
pub(super) use scaled::product;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) enum ArithmeticRule {
    Neg,
    Polar {
        angle: bool,
        lhs: Arc<SavedTensor>,
        rhs: Arc<SavedTensor>,
    },
    Power {
        base: Arc<SavedTensor>,
        exponent: Arc<SavedTensor>,
    },
    Sub,
    Weighted(Box<Weighted>),
    Div {
        numerator: Option<Arc<SavedTensor>>,
        denominator: Arc<SavedTensor>,
    },
}

impl ArithmeticRule {
    pub(super) fn apply(
        &self,
        position: usize,
        grad: &Tensor,
        ctx: &Context<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Sub if position == 0 => Ok(grad.clone()),
            Self::Sub | Self::Neg => grad.neg(),
            Self::Polar { angle, lhs, rhs } => {
                use crate::autograd::{
                    TensorSpec,
                    ir::linear::nonlinear::{self, Source},
                };
                let factor = nonlinear::coefficient(
                    &nonlinear::polar(*angle),
                    position,
                    &TensorSpec::of(grad),
                    |src| match src {
                        Source::Input(0) => ctx.input(lhs, 0),
                        Source::Input(1) => ctx.input(rhs, 1),
                        _ => unreachable!("polar derivatives read the two inputs"),
                    },
                    |op, args| {
                        let result = op.execute(args)?;
                        if args.is_empty() && grad.device().is_cuda() {
                            result.to_device(grad.device())
                        } else {
                            Ok(result)
                        }
                    },
                )?;
                grad.mul(&factor)
            }
            Self::Power { base, exponent } if grad.device().is_cuda() => {
                let x = ctx.input(base, 0)?;
                let y = ctx.input(exponent, 1)?;
                let slope = if position == 0 {
                    let inactive = y.detach().eq_scalar(0f64)?;
                    let safe = inactive.where_cond(&x.ones_like()?, &x)?;
                    y.mul(&safe.pow(&y.affine(1., -1.)?)?)?
                } else {
                    let zero = x.detach().eq_scalar(0f64)?;
                    let positive = y.detach().gt_scalar(0f64)?;
                    let safe = zero.where_cond(&positive.where_cond(&x.ones_like()?, &x)?, &x)?;
                    x.pow(&y)?.mul(&safe.log()?)?
                };
                grad.mul(&slope)
            }
            Self::Power { base, exponent } => weighted(
                if position == 0 {
                    Partial::Base
                } else {
                    Partial::Exponent
                },
                base,
                Operand::Tensor(exponent),
                grad,
                ctx,
            ),
            Self::Weighted(rule) => rule.apply(position, grad, ctx),
            Self::Div {
                numerator,
                denominator,
            } => {
                if position == 0 {
                    return grad.div(&ctx.input(denominator, 1)?);
                }
                let x = numerator.as_ref().ok_or(Error::InvalidArgument {
                    op: "backward",
                    reason: "missing numerator for division",
                })?;
                if grad.device().is_cuda() {
                    // Keep both operands in the graph for nested reverse mode.
                    let a = ctx.input(x, 0)?;
                    let b = ctx.input(denominator, 1)?;
                    return grad.div(&b)?.mul(&a.div(&b)?)?.neg();
                }
                weighted(
                    Partial::Denominator,
                    x,
                    Operand::Tensor(denominator),
                    grad,
                    ctx,
                )
            }
        }
    }
}

#[derive(Clone, Debug)]
enum Operand<T> {
    Tensor(T),
    Scalar(f64),
}

/// Only nested reverse needs this rule. Keep its snapshots off the common
/// node and share both operands with the original forward when possible.
#[derive(Clone, Debug)]
pub(crate) struct Weighted {
    partial: Partial,
    x: Arc<SavedTensor>,
    y: Operand<Arc<SavedTensor>>,
    inner_seed: Arc<SavedTensor>,
}

impl Weighted {
    fn apply(&self, position: usize, grad: &Tensor, ctx: &Context<'_>) -> Result<Tensor> {
        let y = match &self.y {
            Operand::Tensor(y) => Operand::Tensor(y),
            Operand::Scalar(n) => Operand::Scalar(*n),
        };
        let partial = self.partial.derivative(position);
        if !ctx.recording() {
            let inner = (position != 2).then_some(self.inner_seed.as_ref());
            return evaluate(partial, &self.x, &y, inner, grad);
        }
        if position == 2 {
            // The derivative with respect to the seed is the same partial
            // applied to a new cotangent, including both operand histories.
            return weighted(self.partial, &self.x, y, grad, ctx);
        }
        let x = cast(&ctx.input(&self.x, 0)?, DType::F64)?;
        let g = cast(&ctx.input(&self.inner_seed, 2)?, DType::F64)?;
        let h = cast(grad, DType::F64)?;
        let curvature = match y {
            Operand::Scalar(0. | 1.) => return grad.zeros_like(),
            Operand::Scalar(n) => x.powf(n - 2.)?.affine(n * (n - 1.), 0.)?,
            Operand::Tensor(t) => {
                // Integer exponents are static, and all allowed i32
                // exponents convert exactly even for F32 bases.
                let exponent = if t.storage.dtype().is_int() {
                    Tensor::from_saved(t)?.to_dtype(DType::F64)?
                } else {
                    cast(&ctx.input(t, 1)?, DType::F64)?
                };
                curvature(partial, &x, &exponent)?
            }
        };
        cast(&curvature.mul(&g.mul(&h)?)?, grad.dtype())
    }
}

// A nonterminal second partial must itself support both JVP and VJP.
// Sanitize singular inactive lanes before taking a logarithm or power,
// so their reverse passes cannot multiply an invalid value by zero.
fn curvature(partial: Partial, x: &Tensor, y: &Tensor) -> Result<Tensor> {
    use Partial::*;
    match partial {
        NumeratorDenominator => y.powf(-2.)?.neg(),
        DenominatorDenominator => x.affine(2., 0.)?.mul(&y.powf(-3.)?),
        BaseBase => {
            let at_zero = x.eq_scalar(0f64)?;
            let constant = y.eq_scalar(0f64)?.add(&y.eq_scalar(1f64)?)?;
            let base = at_zero.mul(&constant)?.where_cond(&x.ones_like()?, x)?;
            let coefficient = y.mul(&y.affine(1., -1.)?)?;
            coefficient.mul(&base.pow(&y.affine(1., -2.)?)?)
        }
        BaseExponent | ExponentExponent => {
            let inactive = if matches!(partial, BaseExponent) {
                y.eq_scalar(0f64)?.add(&y.gt_scalar(1f64)?)?
            } else {
                y.gt_scalar(0f64)?
            };
            let mask = x.eq_scalar(0f64)?.mul(&inactive)?;
            let base = mask.where_cond(&x.ones_like()?, x)?;
            let value = if matches!(partial, BaseExponent) {
                let coefficient = y.mul(&base.log()?)?.affine(1., 1.)?;
                coefficient.mul(&base.pow(&y.affine(1., -1.)?)?)?
            } else {
                base.pow(y)?.mul(&base.log()?.square()?)?
            };
            mask.where_cond(&x.zeros_like()?, &value)
        }
        Base | Exponent | Denominator => unreachable!("seed partials use the original rule"),
    }
}

pub(super) fn scalar_power_backward(
    x: &Arc<SavedTensor>,
    n: f64,
    grad: &Tensor,
    ctx: &Context<'_>,
) -> Result<Tensor> {
    weighted(Partial::Base, x, Operand::Scalar(n), grad, ctx)
}

fn weighted(
    partial: Partial,
    x: &Arc<SavedTensor>,
    y: Operand<&Arc<SavedTensor>>,
    grad: &Tensor,
    ctx: &Context<'_>,
) -> Result<Tensor> {
    let value = evaluate(partial, x, &y, None, grad)?;
    if !ctx.recording() {
        return Ok(value);
    }
    let base = ctx.input(x, 0)?;
    // Integer powers only have one recorded input.
    let rhs = match y {
        Operand::Tensor(t) if !t.storage.dtype().is_int() => Some(ctx.input(t, 1)?),
        _ => None,
    };
    value.record_optional([Some(&base), rhs.as_ref(), Some(grad)], || {
        Ok(VjpRule::Arithmetic(ArithmeticRule::Weighted(Box::new(
            Weighted {
                partial,
                x: x.clone(),
                y: match y {
                    Operand::Tensor(t) => Operand::Tensor(t.clone()),
                    Operand::Scalar(n) => Operand::Scalar(n),
                },
                inner_seed: grad.save_value("arithmetic_backward")?,
            },
        ))))
    })
}

fn evaluate(
    partial: Partial,
    x: &SavedTensor,
    y: &Operand<&Arc<SavedTensor>>,
    inner: Option<&SavedTensor>,
    grad: &Tensor,
) -> Result<Tensor> {
    match grad.dtype() {
        DType::F32 => typed::<f32>(partial, x, y, inner, grad),
        DType::F64 => typed::<f64>(partial, x, y, inner, grad),
        dtype => Err(Error::UnsupportedDTypeForOp {
            op: "arithmetic_backward",
            dtype,
        }),
    }
}

fn values<T: WithDType + FloatElement>(t: &SavedTensor) -> Result<impl Iterator<Item = f64> + '_> {
    let data = t.storage.as_ref().cpu()?;
    let data = T::cpu_storage_as_slice(data)?;
    Ok(t.layout.strided_index().map(|i| data[i].to_f64()))
}

fn typed<T: WithDType + FloatElement>(
    partial: Partial,
    x: &SavedTensor,
    y: &Operand<&Arc<SavedTensor>>,
    inner: Option<&SavedTensor>,
    grad: &Tensor,
) -> Result<Tensor> {
    if inner.is_none()
        && let Some(result) = contiguous::<T>(partial, x, y, grad)?
    {
        return Ok(result);
    }
    let t = match y {
        Operand::Scalar(n) => return lanes::<T>(partial, x, std::iter::repeat(*n), inner, grad),
        Operand::Tensor(t) => t,
    };
    // The forward checks integer exponents fit i32. Read them directly as f64
    // to keep parity above 2^24 without materializing an expanded exponent.
    let data = t.storage.as_ref().cpu()?;
    macro_rules! integers {
        ($a:expr) => {{
            let y = t.layout.strided_index().map(|j| $a[j] as f64);
            lanes::<T>(partial, x, y, inner, grad)
        }};
    }
    use crate::CpuStorageRef::*;
    match data.as_ref() {
        U8(a) => integers!(a),
        I16(a) => integers!(a),
        I32(a) => integers!(a),
        U32(a) => integers!(a),
        I64(a) => integers!(a),
        _ => lanes::<T>(partial, x, values::<T>(t)?, inner, grad),
    }
}

// Bounding each nonzero factor by [1e-60, 1e60] keeps all products
// through degree four and all quotients of two products normal in f64.
// Every nonzero f32 already satisfies this, including subnormals.
fn bounded<T: WithDType + FloatElement>(data: &[T]) -> bool {
    T::DTYPE == DType::F32
        || data.iter().all(|v| {
            let a = v.to_f64().abs();
            a == 0. || (1e-60..=1e60).contains(&a)
        })
}

fn scalar(y: &Operand<&Arc<SavedTensor>>) -> Option<f64> {
    let t = match y {
        Operand::Scalar(n) => return Some(*n),
        Operand::Tensor(t) => t,
    };
    if t.layout.stride().iter().any(|&s| s != 0) || t.layout.elem_count() == 0 {
        return None;
    }
    let data = t.storage.as_ref().cpu().ok()?;
    let i = t.layout.start_offset();
    use crate::CpuStorageRef::*;
    Some(match data.as_ref() {
        U8(a) => f64::from(a[i]),
        I16(a) => f64::from(a[i]),
        I32(a) => f64::from(a[i]),
        U32(a) => f64::from(a[i]),
        I64(a) => a[i] as f64,
        F32(a) => f64::from(a[i]),
        F64(a) => a[i],
        _ => return None,
    })
}

// Dense first-order pullbacks are common in training. Dispatch outside the
// loop so division and small integer powers can use packed f64 operations.
fn contiguous<T: WithDType + FloatElement>(
    partial: Partial,
    x: &SavedTensor,
    y: &Operand<&Arc<SavedTensor>>,
    grad: &Tensor,
) -> Result<Option<Tensor>> {
    let Some((a, b)) = x.layout.contiguous_offsets() else {
        return Ok(None);
    };
    let Some((c, d)) = grad.layout().contiguous_offsets() else {
        return Ok(None);
    };
    let data = x.storage.as_ref().cpu()?;
    let x = &T::cpu_storage_as_slice(data)?[a..b];
    grad.with_cpu_storage_inner(|storage, _| {
        let g = &T::cpu_storage_ref_as_slice(storage)?[c..d];
        let pairs = x.iter().zip(g).map(|(a, b)| (a.to_f64(), b.to_f64()));
        let output = match (partial, y) {
            (Partial::Denominator, Operand::Tensor(t)) => {
                let Some((start, end)) = t.layout.contiguous_offsets() else {
                    return Ok(None);
                };
                let data = t.storage.as_ref().cpu()?;
                let y = &T::cpu_storage_as_slice(data)?[start..end];
                if !bounded(y) || !bounded(x) || !bounded(g) {
                    return Ok(None);
                }
                Tensor::from_exact_iter(
                    pairs.zip(y).map(|((x, g), y)| {
                        let y = y.to_f64();
                        T::from_f64(-g * x / (y * y))
                    }),
                    grad.shape(),
                    grad.device(),
                )?
            }
            (Partial::Base, Operand::Tensor(t))
                if t.storage.dtype().is_float()
                    && t.layout.is_contiguous()
                    && t.layout.elem_count() > 1 =>
            {
                let (start, end) = t.layout.contiguous_offsets().expect("contiguous exponent");
                let data = t.storage.as_ref().cpu()?;
                let exponents = &T::cpu_storage_as_slice(data)?[start..end];
                Tensor::from_exact_iter(
                    pairs.zip(exponents).map(|((x, g), n)| {
                        let n = n.to_f64();
                        // Finite nonzero f32 coefficients can shift an exponent
                        // by at most 298 bits together. If the power leaves the
                        // f64 range the final f32 is necessarily zero or infinite.
                        let dx = if T::DTYPE == DType::F32
                            && x > 0.
                            && n != 0.
                            && g != 0.
                            && g.is_finite()
                            && n.is_finite()
                        {
                            g * n * x.powf(n - 1.)
                        } else {
                            Partial::Base.evaluate(x, n, g, 1.)
                        };
                        T::from_f64(dx)
                    }),
                    grad.shape(),
                    grad.device(),
                )?
            }
            (Partial::Base, _) => {
                let Some(n @ (2. | 3. | 4.)) = scalar(y) else {
                    return Ok(None);
                };
                if !bounded(x) || !bounded(g) {
                    return Ok(None);
                }
                Tensor::from_exact_iter(
                    pairs.map(|(x, g)| {
                        T::from_f64(match n {
                            2. => 2. * g * x,
                            3. => 3. * g * x * x,
                            _ => 4. * g * x * x * x,
                        })
                    }),
                    grad.shape(),
                    grad.device(),
                )?
            }
            _ => return Ok(None),
        };
        Ok(Some(output))
    })
}

fn lanes<T: WithDType + FloatElement>(
    partial: Partial,
    x: &SavedTensor,
    rhs: impl Iterator<Item = f64>,
    inner: Option<&SavedTensor>,
    grad: &Tensor,
) -> Result<Tensor> {
    let mut inputs = values::<T>(x)?.zip(rhs);
    let mut seeds = inner.map(values::<T>).transpose()?;
    grad.with_cpu_storage_inner(|storage, layout| {
        let outer = T::cpu_storage_ref_as_slice(storage)?;
        let output = layout.strided_index().map(|i| {
            let (x, y) = inputs.next().expect("same element count");
            let g = seeds.as_mut().and_then(Iterator::next).unwrap_or(1.);
            T::from_f64(partial.evaluate(x, y, g, outer[i].to_f64()))
        });
        Tensor::from_exact_iter(output, grad.shape(), grad.device())
    })
}

/// Undo a broadcast by reducing leading axes and expanded singleton axes.
pub(crate) fn sum_to_shape(grad: &Tensor, shape: &Shape) -> Result<Tensor> {
    if grad.shape() == shape {
        return Ok(grad.clone());
    }
    let invalid = || Error::InvalidBroadcast {
        lhs: shape.dims().to_vec(),
        rhs: grad.dims().to_vec(),
    };
    let leading = grad.rank().checked_sub(shape.rank()).ok_or_else(invalid)?;
    let mut axes = Vec::new();
    for (axis, &expanded) in grad.dims().iter().enumerate() {
        if axis >= leading {
            let original = shape.dims()[axis - leading];
            if original == expanded {
                continue;
            }
            if original != 1 {
                return Err(invalid());
            }
        }
        axes.push(axis as isize);
    }
    // In particular, expanding a 1 to a 0 contributes zero at the original
    // position. Avoid an empty reduction with very large inactive dimensions.
    if grad.elem_count() == 0 {
        return Tensor::zeros(shape, grad.dtype(), grad.device());
    }
    grad.sum_dims(&axes, true)?.reshape(shape)
}

impl Weighted {
    pub(in crate::autograd) fn inspection(&self) -> (&'static str, usize) {
        use crate::autograd::inspection::saved_bytes;

        let y = match &self.y {
            Operand::Tensor(y) => Some(y.as_ref()),
            Operand::Scalar(_) => None,
        };
        let op = if matches!(self.partial, Partial::Denominator) {
            "div_backward"
        } else {
            "pow_backward"
        };
        (op, saved_bytes([Some(&self.x), y, Some(&self.inner_seed)]))
    }
}

impl Weighted {
    /// Coefficients of d(seed * partial(x,y)), by active operand occurrence.
    /// Work in F64 as in the nested numerical path. A structural zero has
    /// no residual and does not evaluate a singular inactive power.
    pub(in crate::autograd) fn linear_coefficient(
        &self,
        node: &crate::autograd::graph::Node,
        position: usize,
    ) -> Result<Option<Tensor>> {
        let ctx = Context(node, false);
        let x = ctx.input(&self.x, 0)?.to_dtype(DType::F64)?;
        let slope = match &self.y {
            Operand::Scalar(n) => {
                if *n == 0. || (*n == 1. && position == 0) {
                    return Ok(None);
                }
                if position == 2 {
                    if *n == 1. {
                        return Ok(Some(x.ones_like()?));
                    }
                    x.powf(n - 1.)?.affine(*n, 0.)?
                } else {
                    let seed = ctx.input(&self.inner_seed, 2)?.to_dtype(DType::F64)?;
                    x.powf(n - 2.)?.affine(n * (n - 1.), 0.)?.mul(&seed)?
                }
            }
            Operand::Tensor(t) => {
                let y = if t.storage.dtype().is_int() {
                    Tensor::from_saved(t)?.to_dtype(DType::F64)?
                } else {
                    ctx.input(t, 1)?.to_dtype(DType::F64)?
                };
                if position == 2 {
                    match self.partial {
                        Partial::Base => {
                            let mask = y.eq_scalar(0f64)?;
                            let base = mask.where_cond(&x.ones_like()?, &x)?;
                            y.mul(&base.pow(&y.affine(1., -1.)?)?)?
                        }
                        Partial::Exponent => {
                            let mask = x.eq_scalar(0f64)?.mul(&y.gt_scalar(0f64)?)?;
                            let base = mask.where_cond(&x.ones_like()?, &x)?;
                            base.pow(&y)?.mul(&base.log()?)?
                        }
                        Partial::Denominator => x.div(&y)?.neg()?.div(&y)?,
                        _ => unreachable!("only first partials are recorded"),
                    }
                } else {
                    let seed = ctx.input(&self.inner_seed, 2)?.to_dtype(DType::F64)?;
                    curvature(self.partial.derivative(position), &x, &y)?.mul(&seed)?
                }
            }
        };
        Ok(Some(slope))
    }
}
