#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, grad_wrt, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

fn close(a: &Tensor, b: &[f64]) -> Result<()> {
    let av = a.to_dtype(DType::F64)?.to_vec::<f64>()?;
    assert_eq!(av.len(), b.len());
    let tol = if a.dtype() == DType::F32 { 2e-6 } else { 2e-14 };
    for (&v, &w) in av.iter().zip(b) {
        assert!((v - w).abs() <= tol * (1. + w.abs()), "{v} != {w}");
    }
    Ok(())
}

#[test]
fn global_and_axis_norm_boundaries() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_slice(&[3f64, -4., -0., 0.], [2, 2], &CPU)?
            .to_dtype(dtype)?
            .t()?;
        close(&grad(Tensor::norm)(&x)?, &[0.6, 0., -0.8, 0.])?;
        close(&grad(Tensor::norm_l1)(&x)?, &[1., 0., -1., 0.])?;
        for keep in [true, false] {
            let df = grad(|t| t.vector_norm(0, 2., keep)?.sum_all());
            close(&df(&x)?, &[0.6, 0., -0.8, 0.])?;
            let hvp = grad(|t| df(t)?.sum_all())(&x)?;
            close(&hvp, &[0.224, 0., 0.168, 0.])?;
        }
        let x = Tensor::from_slice(&[2f64, -2., 0., 1.], [2, 2], &CPU)?.to_dtype(dtype)?;
        close(
            &grad(|t| t.vector_norm(1, f64::INFINITY, false)?.sum_all())(&x)?,
            &[0.5, -0.5, 0., 1.],
        )?;
        close(
            &grad(|t| t.vector_norm(1, 0., false)?.sum_all())(&x)?,
            &[0.; 4],
        )?;
        close(
            &grad(|t| t.vector_norm(1, 0.5, false)?.sum_all())(&x)?,
            &[2., -2., 0., 1.],
        )?;
        for size in [[2, 0], [0, 2]] {
            let t = Tensor::zeros(size, dtype, &CPU)?.require_grad()?;
            t.vector_norm(1, 2., true)?.sum_all()?.backward()?;
            assert_eq!(t.grad()?.unwrap().dims(), size);
        }
    }
    Ok(())
}

#[test]
fn normalization_zero_epsilon_and_broadcast_similarity() -> Result<()> {
    let x = Tensor::from_slice(&[0f64, 0., 3., 4.], [2, 2], &CPU)?.require_grad()?;
    let y = Tensor::from_slice(&[1f64, 0.], 2, &CPU)?.require_grad()?;
    x.cosine_similarity(&y, 1, 0.5)?.sum_all()?.backward()?;
    close(&x.grad()?.unwrap(), &[2., 0., 0.128, -0.096])?;
    close(&y.grad()?.unwrap(), &[0., 0.8])?;
    let old = x.grad()?.unwrap();
    close(
        &grad(|a| a.normalize(1, 2., 0.)?.sum_all())(&x)?,
        &[0., 0., 0.032, -0.024],
    )?;
    assert_eq!(old.id(), x.grad()?.unwrap().id());
    let df = grad_wrt(|p| p[0].cosine_similarity(&p[1], 1, 0.5)?.sum_all(), [1, 0])?;
    let mixed = grad_wrt(|p| df(p)?[1].sum_all(), [1])?;
    close(&mixed(&[x.clone(), y.clone()])?[0], &[0., 1.976])?;
    assert!(!no_grad(|| x.normalize(1, 2., 0.))?.requires_grad());
    Ok(())
}

#[test]
fn noncontiguous_seeds_and_nested_directional_differences() -> Result<()> {
    let x = Tensor::from_slice(&[0.3f64, -0.7, 1.1, 0.6, 1.3, 0.8], [3, 2], &CPU)?.t()?;
    let g = x.mul_scalar(2f64)?.add_scalar(0.3)?;
    let u = Tensor::from_slice(&[0.1f64, 0.5, -1., 3., 2., -0.2], [3, 2], &CPU)?.t()?;
    for p in [0.5, 1., 1.5, 2., 3., f64::INFINITY] {
        let f = |t: &Tensor| t.normalize(0, p, 0.01);
        let df = |t: &Tensor| vjp(f, t)?.1.apply(&g);
        let hvp = grad(|t| df(t)?.mul(&u)?.sum_all())(&x)?;
        let jvp = grad(|s| vjp(f, &x)?.1.apply(s)?.mul(&u)?.sum_all())(&g)?;
        for h in [1e-5, 1e-6] {
            let shift = u.mul_scalar(h)?;
            let plus = x.add(&shift)?;
            let minus = x.sub(&shift)?;
            for (result, delta) in [
                (&hvp, df(&plus)?.sub(&df(&minus)?)?),
                (&jvp, f(&plus)?.sub(&f(&minus)?)?),
            ] {
                let approx = delta.div_scalar(2. * h)?;
                for (a, b) in result.to_vec::<f64>()?.iter().zip(approx.to_vec::<f64>()?) {
                    assert!((a - b).abs() <= 1e-8 + 1e-7 * b.abs(), "{p}: {a} != {b}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn extreme_norm_gradient_survives_overflow_and_underflow() -> Result<()> {
    let tiny = f64::from_bits(1);
    for v in [f64::MAX, tiny] {
        let x = Tensor::from_slice(&[v, v, -v, -v], 4, &CPU)?;
        assert_eq!(
            grad(Tensor::norm)(&x)?.to_vec::<f64>()?,
            [0.5, 0.5, -0.5, -0.5]
        );
        let seed = Tensor::from_slice(&[v, -v, v, -v], 4, &CPU)?;
        let dx = vjp(|t| t.normalize(0, 2., 0.), &x)?.1.apply(&seed)?;
        assert_eq!(dx.to_vec::<f64>()?, [0.5, -0.5, 0.5, -0.5]);
    }
    let x = Tensor::from_slice(&[1e200f64, -1e-200], 2, &CPU)?;
    let g = Tensor::full(1e300f64, (), &CPU)?;
    let dx = vjp(Tensor::norm, &x)?.1.apply(&g)?.to_vec::<f64>()?;
    assert!(dx[1].is_sign_negative() && (dx[1] / -1e-100 - 1.).abs() < 1e-14);
    Ok(())
}

#[test]
fn full_exponent_range_and_quadratic_epsilon_continuation() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, -1.], 2, &CPU)?;
    let norm = |t: &Tensor| t.vector_norm(0, 1e20, false);
    close(&grad(norm)(&x)?, &[0.5, -0.5])?;
    close(&grad(|t| grad(norm)(t)?.sum_all())(&x)?, &[5e19, 5e19])?;
    let tiny = f64::from_bits(1);
    let g = Tensor::full(f64::MAX, (), &CPU)?;
    let x = Tensor::from_slice(&[f64::MAX, 1.], 2, &CPU)?;
    let dx = vjp(|t| t.vector_norm(0, 3., false), &x)?.1.apply(&g)?;
    assert_eq!(dx.to_vec::<f64>()?, [f64::MAX, f64::MAX.recip()]);
    let y = Tensor::from_slice(&[tiny, f64::MAX], 2, &CPU)?;
    let x = Tensor::from_slice(&[0f64, 1.], 2, &CPU)?;
    let dx = vjp(|t| t.cosine_similarity(&y, 0, 0.), &x)?.1.apply(&g)?;
    assert_eq!(dx.to_vec::<f64>()?, [tiny, 0.]);
    let x = Tensor::from_slice(&[0f64, 0.2], 2, &CPU)?;
    let y = Tensor::from_slice(&[0.1f64, 0.], 2, &CPU)?;
    let f = |p: &[Tensor]| p[0].cosine_similarity(&p[1], 0, 0.5);
    let dx = grad_wrt(f, [0])?;
    let h = grad_wrt(|p| dx(p)?[0].sum_all(), [0, 1])?(&[x, y])?;
    close(&h[0], &[0., 0.])?;
    close(&h[1], &[4., 4.])?;
    Ok(())
}
