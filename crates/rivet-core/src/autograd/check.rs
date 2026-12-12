//! Directional finite differences for reverse rules. The numerical path
//! calls the original function with independent perturbed values, not its VJP.
use super::{AutogradError, AutogradErrorKind, TransformError, no_grad, try_vjp_many};
use crate::cpu_backend::math::FloatElement;
use crate::{DType, Error, Result, Tensor, WithDType};

/// Treatment of a detected disagreement between one-sided slopes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NonSmooth {
    /// Require the two extrapolated one-sided slopes to agree.
    #[default]
    Strict,
    /// Compare with the central difference even at a corner.
    Central,
    /// Accept a slope between the two one-sided limits at a corner.
    Subgradient,
}

/// The defaults target well-conditioned CPU F64 functions. F32 generally
/// needs a larger step and tolerances to resolve a perturbation.
#[derive(Clone, Copy, Debug)]
pub struct GradCheckOptions {
    pub step: f64,
    pub rtol: f64,
    pub atol: f64,
    pub nonsmooth: NonSmooth,
}

impl Default for GradCheckOptions {
    fn default() -> Self {
        Self {
            step: 1e-6,
            rtol: 1e-5,
            atol: 1e-7,
            nonsmooth: NonSmooth::Strict,
        }
    }
}

impl GradCheckOptions {
    fn validate(self) -> Result<()> {
        if !self.step.is_finite()
            || self.step * 0.5 <= 0.
            || !self.rtol.is_finite()
            || self.rtol < 0.
            || !self.atol.is_finite()
            || self.atol < 0.
        {
            return Err(Error::InvalidArgument {
                op: "gradcheck",
                reason: "expected a finite positive step and finite nonnegative rtol and atol",
            });
        }
        Ok(())
    }

    fn matches(self, analytic: f64, center: f64, limits: Option<(f64, f64)>) -> bool {
        let close = |x: f64, y: f64| (x - y).abs() <= self.atol + self.rtol * y.abs();
        if !analytic.is_finite() || !center.is_finite() {
            return false;
        }
        if let Some((left, right)) = limits {
            if !left.is_finite() || !right.is_finite() {
                return false;
            }
            if !close(left, right) {
                return self.nonsmooth == NonSmooth::Subgradient
                    && ((left.min(right)..=left.max(right)).contains(&analytic)
                        || close(analytic, left)
                        || close(analytic, right));
            }
        }
        close(analytic, center)
    }
}

type Checked<T, E> = std::result::Result<T, TransformError<E>>;

fn unwrap_nested<E>(error: TransformError<TransformError<E>>) -> TransformError<E> {
    match error {
        TransformError::Core(e) => TransformError::Core(e),
        TransformError::Callback(e) => e,
    }
}

fn core(error: TransformError<Error>) -> Error {
    match error {
        TransformError::Core(e) | TransformError::Callback(e) => e,
    }
}

fn compatible(expected: &[Tensor], values: &[Tensor], role: &'static str) -> Result<()> {
    if expected.len() != values.len() {
        return Err(Error::InvalidArgument {
            op: role,
            reason: "incorrect tensor count",
        });
    }
    for (i, (x, v)) in expected.iter().zip(values).enumerate() {
        if x.shape() != v.shape() || x.dtype() != v.dtype() || !x.device().same_device(v.device()) {
            return Err(Error::Autograd(AutogradError {
                kind: AutogradErrorKind::SeedMismatch,
                op: role,
                dtype: x.dtype(),
                reason: format!(
                    "tensor {i} expected {:?} {} on {:?}, got {:?} {} on {:?}",
                    x.dims(),
                    x.dtype().name(),
                    x.device(),
                    v.dims(),
                    v.dtype().name(),
                    v.device()
                )
                .into(),
            }));
        }
    }
    Ok(())
}

fn zeros(like: &[Tensor]) -> Result<Vec<Tensor>> {
    like.iter()
        .map(|x| Tensor::zeros((), x.dtype(), x.device())?.broadcast_as(x.shape()))
        .collect()
}

// Generate one basis vector at a time, never the full identity matrix.
fn projections<E>(
    like: &[Tensor],
    explicit: &[Tensor],
    role: &'static str,
    mut check: impl FnMut(&[Tensor]) -> Checked<bool, E>,
) -> Checked<bool, E> {
    if !explicit.is_empty() {
        compatible(like, explicit, role)?;
        return check(explicit);
    }
    let mut vectors = zeros(like)?;
    if like.iter().all(|t| t.elem_count() == 0) {
        return check(&vectors);
    }
    for (i, t) in like.iter().enumerate() {
        let zero = vectors[i].clone();
        for j in 0..t.elem_count() {
            let j = isize::try_from(j).map_err(|_| Error::ShapeElementCountOverflow)?;
            vectors[i] =
                Tensor::eye(1, t.elem_count(), j, t.dtype(), t.device())?.reshape(t.shape())?;
            if !check(&vectors)? {
                return Ok(false);
            }
        }
        vectors[i] = zero;
    }
    Ok(true)
}

// All operands have already been validated. Read in logical order, so
// checking a transposed view needs no packing or intermediate Tensor.
fn visit(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    mut f: impl FnMut(f64, f64, f64) -> bool,
) -> Result<bool> {
    fn typed<T: WithDType + FloatElement>(
        a: &Tensor,
        b: &Tensor,
        c: &Tensor,
        f: &mut impl FnMut(f64, f64, f64) -> bool,
    ) -> Result<bool> {
        a.with_cpu_storage_inner(|av, al| {
            b.with_cpu_storage_inner(|bv, bl| {
                c.with_cpu_storage_inner(|cv, cl| {
                    let a = T::cpu_storage_ref_as_slice(av)?;
                    let b = T::cpu_storage_ref_as_slice(bv)?;
                    let c = T::cpu_storage_ref_as_slice(cv)?;
                    Ok(al
                        .strided_index()
                        .zip(bl.strided_index())
                        .zip(cl.strided_index())
                        .all(|((i, j), k)| f(a[i].to_f64(), b[j].to_f64(), c[k].to_f64())))
                })
            })
        })
    }
    match a.dtype() {
        DType::F32 => typed::<f32>(a, b, c, &mut f),
        DType::F64 => typed::<f64>(a, b, c, &mut f),
        dtype => Err(Error::UnsupportedDTypeForOp {
            op: "gradcheck",
            dtype,
        }),
    }
}

// Take differences before contraction to avoid subtracting two large sums.
fn contract(a: &[Tensor], minus: Option<&[Tensor]>, weights: &[Tensor]) -> Result<f64> {
    compatible(a, weights, "gradcheck projection")?;
    let mut total = 0.;
    for (i, (value, weight)) in a.iter().zip(weights).enumerate() {
        let other = minus.map_or(value, |b| &b[i]);
        visit(value, other, weight, |x, y, g| {
            let d = if minus.is_some() { x - y } else { x };
            total = d.mul_add(g, total);
            total.is_finite()
        })?;
    }
    Ok(total)
}

/// Compare the reverse derivative against directional differences while
/// preserving errors from a foreign callback. Empty directions or seeds
/// request coordinate-by-coordinate checks on the corresponding side.
pub fn try_gradcheck<F, E>(
    f: F,
    inputs: &[Tensor],
    directions: &[Tensor],
    seeds: &[Tensor],
    options: GradCheckOptions,
) -> Checked<bool, E>
where
    F: Fn(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    options.validate()?;
    let (outputs, pb) = try_vjp_many(&f, inputs)?;
    if !seeds.is_empty() {
        compatible(&outputs, seeds, "gradcheck seed")?;
    }
    projections(inputs, directions, "gradcheck direction", |u| {
        let evaluate = |step: f64| -> Checked<Option<Vec<Tensor>>, E> {
            let point = no_grad(|| {
                inputs
                    .iter()
                    .zip(u)
                    .map(|(x, d)| x.add(&d.affine(step, 0.)?))
                    .collect::<Result<Vec<_>>>()
            })?;
            // A rounded-away step would make a detached gradient appear valid.
            for ((x, d), p) in inputs.iter().zip(u).zip(&point) {
                if !visit(x, d, p, |x, d, p| {
                    x.is_finite() && p.is_finite() && (d == 0. || p != x)
                })? {
                    return Ok(None);
                }
            }
            let output = f(&point).map_err(TransformError::Callback)?;
            compatible(&outputs, &output, "gradcheck perturbed output")?;
            Ok(Some(output))
        };
        let h = options.step;
        let Some(plus) = evaluate(h)? else {
            return Ok(false);
        };
        let Some(minus) = evaluate(-h)? else {
            return Ok(false);
        };
        let half = if options.nonsmooth == NonSmooth::Central {
            None
        } else {
            let Some(right) = evaluate(h * 0.5)? else {
                return Ok(false);
            };
            let Some(left) = evaluate(-h * 0.5)? else {
                return Ok(false);
            };
            Some((right, left))
        };
        projections(&outputs, seeds, "gradcheck seed", |g| {
            let analytical = contract(&pb.apply(g)?, None, u)?;
            let center = contract(&plus, Some(&minus), g)? / (2. * h);
            // Extrapolate each side independently. The O(h) curvature
            // term then cancels on a smooth function.
            let limits = if let Some((right, left)) = &half {
                let l = (4. * contract(&outputs, Some(left), g)?
                    - contract(&outputs, Some(&minus), g)?)
                    / h;
                let r = (4. * contract(right, Some(&outputs), g)?
                    - contract(&plus, Some(&outputs), g)?)
                    / h;
                Some((l, r))
            } else {
                None
            };
            Ok(options.matches(analytical, center, limits))
        })
    })
}

/// Check an arbitrary number of tensor inputs and outputs. A false result
/// means a numerical mismatch or nonfinite slope. Invalid arguments and
/// unsupported derivatives are reported as errors.
pub fn gradcheck<F>(
    f: F,
    inputs: &[Tensor],
    directions: &[Tensor],
    seeds: &[Tensor],
    options: GradCheckOptions,
) -> Result<bool>
where
    F: Fn(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_gradcheck(f, inputs, directions, seeds, options).map_err(core)
}

/// Apply the same checker to (x, g) -> J(x)^T g, including the dependence
/// on the inner cotangent. Callback errors retain their original type.
pub fn try_gradgradcheck<F, E>(
    f: F,
    inputs: &[Tensor],
    directions: &[Tensor],
    seeds: &[Tensor],
    options: GradCheckOptions,
) -> Checked<bool, E>
where
    F: Fn(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    options.validate()?;
    if !directions.is_empty() {
        compatible(inputs, directions, "gradgradcheck direction")?;
    }
    let (outputs, _) = try_vjp_many(&f, inputs)?;
    projections(&outputs, seeds, "gradgradcheck seed", |g| {
        let args = inputs.iter().chain(g).cloned().collect::<Vec<_>>();
        let adjoint = |args: &[Tensor]| -> Checked<Vec<Tensor>, E> {
            let (x, weights) = args.split_at(inputs.len());
            let (_, pb) = try_vjp_many(&f, x)?;
            Ok(pb.apply(weights)?)
        };
        let verify = |direction: &[Tensor]| {
            try_gradcheck(adjoint, &args, direction, &[], options).map_err(unwrap_nested)
        };
        if directions.is_empty() {
            return verify(&[]);
        }
        // Do not mix the two directions: opposite errors in the input
        // and seed paths must not cancel one another.
        let mut dx = directions.to_vec();
        dx.extend(zeros(g)?);
        if !verify(&dx)? {
            return Ok(false);
        }
        let mut dg = zeros(inputs)?;
        dg.extend_from_slice(g);
        verify(&dg)
    })
}

/// Check second derivatives and the mixed derivative with respect to seeds.
pub fn gradgradcheck<F>(
    f: F,
    inputs: &[Tensor],
    directions: &[Tensor],
    seeds: &[Tensor],
    options: GradCheckOptions,
) -> Result<bool>
where
    F: Fn(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_gradgradcheck(f, inputs, directions, seeds, options).map_err(core)
}
