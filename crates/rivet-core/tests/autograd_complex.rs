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
