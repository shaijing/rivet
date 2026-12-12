//! Complex derivatives use the real inner product Re(sum(conj(u) * v)).
//! Thus a real loss has gradient ∂L/∂x + i ∂L/∂y. A complex map may be
//! real-linear, including conjugation. The holomorphic API checks its
//! stronger contract locally with two independent scalar cotangents.
use super::{Linearization, linearize, vjp};
use crate::{ComplexTensor as C, DType, Error, Result, Tensor, WithDType};

pub struct ComplexLinearization(Linearization);

impl ComplexLinearization {
    pub fn apply(&self, direction: &C) -> Result<C> {
        C::from_packed(self.0.apply_one(direction.packed())?)
    }
    pub fn transpose(&self, seed: &C) -> Result<C> {
        C::from_packed(self.0.transpose_one(seed.packed())?)
    }
    pub fn apply_once(self, direction: &C) -> Result<C> {
        self.apply(direction)
    }
}

pub struct ComplexPullback(ComplexLinearization);
impl ComplexPullback {
    pub fn apply(&self, seed: &C) -> Result<C> {
        self.0.transpose(seed)
    }
    pub fn apply_once(self, seed: &C) -> Result<C> {
        self.apply(seed)
    }
}

pub fn complex_linearize(
    f: impl FnOnce(&C) -> Result<C>,
    x: &C,
) -> Result<(C, ComplexLinearization)> {
    let (y, l) = linearize(
        |v| Ok(f(&C::from_packed(v.clone())?)?.into_packed()),
        x.packed(),
    )?;
    Ok((C::from_packed(y)?, ComplexLinearization(l)))
}
pub fn complex_jvp(f: impl FnOnce(&C) -> Result<C>, x: &C, d: &C) -> Result<(C, C)> {
    let (y, push) = complex_linearize(f, x)?;
    Ok((y, push.apply_once(d)?))
}
pub fn complex_vjp(f: impl FnOnce(&C) -> Result<C>, x: &C) -> Result<(C, ComplexPullback)> {
    let (y, push) = complex_linearize(f, x)?;
    Ok((y, ComplexPullback(push)))
}

/// A real scalar objective. The gradient is represented in the same complex
/// coordinates as the input, with no implicit factor of two.
pub fn complex_value_and_grad<F: Fn(&C) -> Result<Tensor>>(
    f: F,
) -> impl Fn(&C) -> Result<(Tensor, C)> {
    move |x| {
        let (y, pb) = vjp(|v| f(&C::from_packed(v.clone())?), x.packed())?;
        if y.rank() != 0 {
            return Err(Error::InvalidArgument {
                op: "complex_grad",
                reason: "expected a real scalar loss",
            });
        }
        Ok((y, C::from_packed(pb.apply_scalar()?)?))
    }
}
pub fn complex_grad<F: Fn(&C) -> Result<Tensor>>(f: F) -> impl Fn(&C) -> Result<C> {
    let both = complex_value_and_grad(f);
    move |x| Ok(both(x)?.1)
}

// The two rows of the real Jacobian must satisfy v = i u. Compare
// separately for each complex input so a large derivative elsewhere
// cannot mask an antiholomorphic term. Normalize before subtracting:
// opposing finite maxima must not overflow, and subnormals must count.
fn satisfies_cr<T: WithDType + Into<f64>>(u: &C, v: &C, tolerance: f64) -> Result<bool> {
    u.packed().with_cpu_storage_inner(|us, ul| {
        let a = T::cpu_storage_ref_as_slice(us)?;
        v.packed().with_cpu_storage_inner(|vs, vl| {
            let b = T::cpu_storage_ref_as_slice(vs)?;
            // ComplexTensor::from_packed guarantees unit stride within a pair.
            Ok(ul
                .block_offsets(u.rank())
                .zip(vl.block_offsets(v.rank()))
                .all(|(i, j)| {
                    let [x, y, p, q]: [f64; 4] = [a[i], a[i + 1], b[j], b[j + 1]].map(Into::into);
                    if ![x, y, p, q].iter().all(|c| c.is_finite()) {
                        return false;
                    }
                    let scale = x.abs().max(y.abs()).max(p.abs()).max(q.abs());
                    scale == 0.
                        || ((p / scale + y / scale).abs() <= tolerance
                            && (q / scale - x / scale).abs() <= tolerance)
                }))
        })
    })
}

/// Return the complex derivative of a complex scalar function. The numerical
/// Cauchy–Riemann test is local and cannot certify a neighborhood.
pub fn holomorphic_grad<F: Fn(&C) -> Result<C>>(f: F) -> impl Fn(&C) -> Result<C> {
    move |x| {
        let (y, linear) = complex_linearize(&f, x)?;
        if y.rank() != 0 {
            return Err(Error::InvalidArgument {
                op: "holomorphic_grad",
                reason: "expected a complex scalar result",
            });
        }
        let dtype = y.packed().dtype();
        let one = Tensor::ones((), dtype, y.device())?;
        let zero = one.zeros_like()?;
        let u = linear.transpose(&C::from_parts(&one, &zero)?)?;
        let v = linear.transpose(&C::from_parts(&zero, &one)?)?;
        let tolerance = if dtype == DType::F32 || x.packed().dtype() == DType::F32 {
            2e-5
        } else {
            2e-12
        };
        let valid = if u.packed().dtype() == DType::F32 {
            satisfies_cr::<f32>(&u, &v, tolerance)?
        } else {
            satisfies_cr::<f64>(&u, &v, tolerance)?
        };
        if !valid {
            return Err(Error::InvalidArgument {
                op: "holomorphic_grad",
                reason: "local derivative violates Cauchy-Riemann equations",
            });
        }
        u.conj()
    }
}
