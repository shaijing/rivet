#![cfg(feature = "autograd")]
use rivet_core::{
    ComplexTensor as C, Device, FftNorm, Result, Tensor,
    autograd::{
        complex_grad, complex_jvp, complex_linearize, complex_value_and_grad, complex_vjp,
        holomorphic_grad,
    },
};
fn z(x: f64, y: f64) -> Result<C> {
    C::from_packed(Tensor::from_slice(&[x, y], 2, &Device::Cpu)?)
}
fn close(actual: &C, expected: &C) -> Result<()> {
    assert!(
        actual
            .packed()
            .all_close(expected.packed(), 1e-11, 1e-11, false)?
    );
    Ok(())
}
fn field(x: &C) -> Result<C> {
    x.mul(x)?.add(&x.conj()?)
}

#[test]
fn real_linear_transpose_and_holomorphic_projection() -> Result<()> {
    let x = z(2., 3.)?;
    let v = z(1., -2.)?;
    let w = z(-1., 4.)?;
    let (y, l) = complex_linearize(field, &x)?;
    close(&y, &z(-3., 9.)?)?;
    let expected = x.mul(&v)?.add(&x.mul(&v)?)?.add(&v.conj()?)?;
    let adjoint = x
        .conj()?
        .mul(&w)?
        .add(&x.conj()?.mul(&w)?)?
        .add(&w.conj()?)?;
    close(&l.apply(&v)?, &expected)?;
    close(&l.transpose(&w)?, &adjoint)?;
    close(&complex_jvp(field, &x, &v)?.1, &expected)?;
    let (_, pb) = complex_vjp(field, &x)?;
    close(&pb.apply_once(&w)?, &adjoint)?;
    let real = |a: &C, b: &C| a.packed().mul(b.packed())?.sum_all()?.to_scalar::<f64>();
    assert_eq!(real(&expected, &w)?, real(&v, &adjoint)?);
    assert!(holomorphic_grad(field)(&x).is_err());
    let cube = |z: &C| z.mul(z)?.mul(z);
    close(
        &holomorphic_grad(holomorphic_grad(cube))(&x)?,
        &z(12., 18.)?,
    )?;
    Ok(())
}

#[test]
fn parseval_and_real_hessian_vector_product() -> Result<()> {
    let x = C::from_packed(Tensor::from_slice(
        &[1., 2., 3., -4., -2., 0.5],
        (3, 2),
        &Device::Cpu,
    )?)?;
    let energy = |v: &C| v.fft(-1, None, FftNorm::Ortho)?.abs_square()?.sum_all();
    let (y, dx) = complex_value_and_grad(energy)(&x)?;
    assert!((y.to_scalar::<f64>()? - 34.25).abs() < 1e-10);
    close(&dx, &x.add(&x)?)?;
    let v = x.conj()?;
    let (_, hv) = complex_jvp(complex_grad(energy), &x, &v)?;
    close(&hv, &v.add(&v)?)
}

#[test]
fn cauchy_riemann_is_relative_per_input_even_at_extreme_scales() -> Result<()> {
    use rivet_core::DType;
    for (dtype, large, tiny) in [
        (DType::F64, f64::MAX, f64::from_bits(1)),
        (DType::F32, f32::MAX as f64, f32::from_bits(1) as f64),
    ] {
        let pair = |x, y| Tensor::from_slice(&[x, y], 2, &Device::Cpu)?.to_dtype(dtype);
        let x = C::from_real(&pair(0., 0.)?)?;
        let coefficients = C::from_real(&pair(large, tiny)?)?;
        let f = |t: &C| t.mul(&coefficients)?.sum_all();
        let valid = holomorphic_grad(f)(&x)?;
        assert_eq!(
            valid.real()?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            [large, tiny]
        );
        let real = pair(large, tiny)?;
        let imag = pair(large, -tiny)?;
        assert!(
            holomorphic_grad(|t: &C| {
                C::from_parts(&t.real()?.mul(&real)?, &t.imag()?.mul(&imag)?)?.sum_all()
            })(&x)
            .is_err()
        );
        assert!(holomorphic_grad(|t: &C| t.conj()?.mul(&coefficients)?.sum_all())(&x).is_err());
        let infinite = pair(f64::INFINITY, 1.)?;
        assert!(
            holomorphic_grad(|t: &C| C::from_parts(
                &t.real()?.mul(&infinite)?,
                &t.imag()?.mul(&infinite)?
            )?
            .sum_all())(&x)
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn cauchy_riemann_compares_coordinate_pairs_after_cancellation() -> Result<()> {
    let x = C::from_packed(Tensor::from_slice(
        &[1e-10f32, 1e-10, 1e10, 1e10],
        [2, 2],
        &Device::Cpu,
    )?)?;
    let one = C::from_real(&Tensor::full(1f32, (), &Device::Cpu)?)?;
    let g = holomorphic_grad(|t: &C| one.div(t)?.sum_all())(&x)?;
    let residual = g.mul(&x)?.mul(&x)?.add(&one)?;
    assert!(residual.abs()?.max_all()?.to_scalar::<f32>()? < 5e-6);
    Ok(())
}
