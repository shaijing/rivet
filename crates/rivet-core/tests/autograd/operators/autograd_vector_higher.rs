#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, grad_wrt, jvp, vjp},
};

fn pair(x: &Tensor) -> Result<Tensor> {
    Tensor::stack(&[x, &x.ones_like()?], 0)
}

fn derivative(f: &dyn Fn(&Tensor) -> Result<Tensor>, x: &Tensor, n: usize) -> Result<Tensor> {
    if n == 0 {
        f(x)
    } else {
        grad(|t| derivative(f, t, n - 1))(x)
    }
}

fn check(t: Tensor, expected: f64) -> Result<()> {
    let tol = if t.dtype() == DType::F32 { 2e-6 } else { 2e-12 };
    let actual = t.to_dtype(DType::F64)?.to_scalar::<f64>()?;
    assert!(
        (actual - expected).abs() < tol * (1. + expected.abs()),
        "{actual} != {expected}"
    );
    Ok(())
}

#[test]
fn lp_norm_and_normalized_coordinate() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::full(1f64, (), &Device::Cpu)?.to_dtype(dtype)?;
        for p in [0.5, 1., 1.5, 2., 3.5, 4.] {
            // At t=1, d^3/dt^3 (1 + t^p)^q.
            let third = |q: f64| {
                let r = q - 1.;
                q * p
                    * 2f64.powf(q - 3.)
                    * (4. * (p - 1.) * (p - 2.) + 6. * r * p * (p - 1.) + r * (r - 1.) * p * p)
            };
            let norm = |t: &Tensor| pair(t)?.vector_norm(0, p, false);
            let normalized = |t: &Tensor| pair(t)?.normalize(0, p, 0.)?.get(1);
            check(derivative(&norm, &x, 3)?, third(1. / p))?;
            check(derivative(&normalized, &x, 3)?, third(-1. / p))?;
            check(jvp(grad(grad(normalized)), &x, &x)?.1, third(-1. / p))?;
        }
    }
    Ok(())
}

#[test]
fn smooth_zero_components_and_fixed_branches() -> Result<()> {
    let zero = Tensor::full(0f64, (), &Device::Cpu)?;
    check(derivative(&|t| pair(t)?.norm(), &zero, 6)?, 45.)?;
    check(
        derivative(&|t| pair(t)?.vector_norm(0, 4., true)?.sum_all(), &zero, 4)?,
        6.,
    )?;
    check(
        derivative(&|t| pair(t)?.normalize(0, 4., 0.)?.get(1), &zero, 4)?,
        -6.,
    )?;
    check(
        derivative(&|t| pair(t)?.normalize(0, 2., 2.)?.get(1), &zero, 4)?,
        0.,
    )?;
    check(
        derivative(&|t| pair(t)?.vector_norm(0, 0., false), &zero, 3)?,
        0.,
    )?;
    check(
        derivative(
            &|t| t.unsqueeze(0)?.normalize(0, 2., 0.)?.sum_all(),
            &zero,
            3,
        )?,
        0.,
    )?;
    let tie = zero.ones_like()?;
    // |z| rounds to 1, but both components still contribute to the norm.
    let seeded = grad(|s| grad(grad(|t| pair(t)?.vector_norm(0, 1e20, false)?.mul(s)))(&tie));
    check(seeded(&tie)?, 2.5e19)?;
    check(
        derivative(
            &|t| pair(t)?.normalize(0, f64::INFINITY, 0.)?.get(1),
            &tie,
            3,
        )?,
        -0.75,
    )?;
    Ok(())
}

#[test]
fn cosine_mixed_partials_and_inner_seed() -> Result<()> {
    let zero = Tensor::full(0f64, (), &Device::Cpu)?;
    // (a+b)/sqrt((1+a^2)(1+b^2)) has mixed partial aab = -1 at the origin.
    let cosine = |p: &[Tensor]| pair(&p[0])?.cosine_similarity(&pair(&p[1])?.flip(&[0])?, 0, 0.);
    for axes in [[0, 0, 1], [0, 1, 0], [1, 0, 0]] {
        let first = grad_wrt(cosine, [axes[0]])?;
        let second = grad_wrt(|p| Ok(first(p)?.remove(0)), [axes[1]])?;
        let third = grad_wrt(|p| Ok(second(p)?.remove(0)), [axes[2]])?;
        check(third(&[zero.clone(), zero.clone()])?.remove(0), -1.)?;
    }
    // Differentiate d/dx g*x/sqrt(1+x^2) in g and in x.
    let pull = |p: &[Tensor]| vjp(Tensor::norm, &pair(&p[0])?)?.1.apply(&p[1])?.get(0);
    for axes in [[0, 1], [1, 0]] {
        let first = grad_wrt(pull, [axes[0]])?;
        let second = grad_wrt(|p| Ok(first(p)?.remove(0)), [axes[1]])?;
        check(second(&[zero.clone(), zero.clone()])?.remove(0), 1.)?;
    }
    Ok(())
}
