use rivet_core::{ComplexDType, ComplexTensor as C, DType, Device, FftNorm, Result, Tensor};

const CPU: Device = Device::Cpu;

fn packed(data: &[f64], shape: &[usize]) -> Result<C> {
    C::from_packed(Tensor::from_slice(data, shape, &CPU)?)
}

#[test]
fn storage_views_and_precision_follow_the_logical_array() -> Result<()> {
    let real = Tensor::from_slice(&[1f32, 2., 3.], [3], &CPU)?;
    let imag = Tensor::from_slice(&[4f64, 5.], [2, 1], &CPU)?;
    let z = C::from_parts(&real, &imag)?;
    assert_eq!(z.dtype(), ComplexDType::C128);
    assert_eq!(z.dims(), [2, 3]);
    assert_eq!(z.packed().dims(), [2, 3, 2]);
    assert_eq!(
        z.packed().to_vec::<f64>()?,
        [1., 4., 2., 4., 3., 4., 1., 5., 2., 5., 3., 5.]
    );
    assert!(z.packed().same_storage(&z.real()?));
    assert_eq!(z.imag()?.to_vec::<f64>()?, [4., 4., 4., 5., 5., 5.]);
    assert_eq!(z.sum(-1, true)?.dims(), [2, 1]);
    assert_eq!(z.sum_all()?.packed().to_vec::<f64>()?, [12., 27.]);
    let z32 = z.to_dtype(ComplexDType::C64)?;
    assert_eq!(z32.packed().dtype(), DType::F32);
    assert_eq!((&z32 + &imag)?.dtype(), ComplexDType::C128);
    assert_eq!(
        (&real - &z)?.imag()?.to_vec::<f64>()?,
        [-4., -4., -4., -5., -5., -5.]
    );
    assert!(C::from_packed(real).is_err());
    assert!(C::from_packed(Tensor::ones(2, DType::I64, &CPU)?).is_err());
    assert!(z.sum(2, false).is_err());
    Ok(())
}

#[test]
fn hermitian_matmul_and_stable_extreme_division() -> Result<()> {
    let a = packed(&[1., 2., 3., -1., 4., 0., 0., 1.], &[2, 2, 2])?;
    let h = a.hermitian()?;
    assert_eq!(
        h.packed().to_vec::<f64>()?,
        [1., -2., 4., 0., 3., 1., 0., -1.]
    );
    let gram = h.matmul(&a)?;
    assert_eq!(
        gram.packed().to_vec::<f64>()?,
        [21., 0., 1., -3., 1., 3., 11., 0.]
    );
    let x = packed(&[1e300, 1e300, 1e-300, -1e-300], &[2, 2])?;
    assert_eq!((&x / &x)?.packed().to_vec::<f64>()?, [1., 0., 1., 0.]);
    assert_eq!(
        (&a * &a.conj()?)?.real()?.to_vec::<f64>()?,
        a.abs_square()?.to_vec::<f64>()?
    );
    let i = packed(&[0., std::f64::consts::PI], &[2])?;
    let e = i.exp()?;
    assert!((e.real()?.to_scalar::<f64>()? + 1.).abs() < 1e-14);
    assert!(e.imag()?.to_scalar::<f64>()?.abs() < 1e-14);
    Ok(())
}

#[test]
fn fft_uses_logical_axes_and_existing_normalizations() -> Result<()> {
    let z = packed(
        &[1., 1., 2., -1., 3., 0., -1., 2., 2., 1., 4., 3.],
        &[2, 3, 2],
    )?;
    for dim in [0, -1] {
        for norm in [FftNorm::Forward, FftNorm::Backward, FftNorm::Ortho] {
            let y = z.fft(dim, None, norm)?;
            let x = y.ifft(dim, None, norm)?;
            assert!(x.packed().all_close(z.packed(), 1e-13, 1e-13, false)?);
        }
    }
    assert_eq!(z.fft(-1, Some(5), FftNorm::Ortho)?.dims(), [2, 5]);
    assert!(z.fft(2, None, FftNorm::Backward).is_err());
    Ok(())
}

#[cfg(feature = "autograd")]
#[test]
fn explicit_seed_and_component_histories_remain_differentiable() -> Result<()> {
    use rivet_core::autograd::grad;
    let x = packed(&[2., 3.], &[2])?.require_grad()?;
    let seed = packed(&[1., -1.], &[2])?;
    x.mul(&x)?.backward(&seed)?;
    assert_eq!(x.grad()?.unwrap().packed().to_vec::<f64>()?, [-2., -10.]);
    x.zero_grad()?;
    assert!(x.grad()?.is_none());
    let y = Tensor::full(4f64, (), &CPU)?;
    let real = Tensor::full(3f32, (), &CPU)?;
    let f = |r: &Tensor| C::from_parts(r, &y)?.abs_square();
    assert_eq!(grad(f)(&real)?.to_scalar::<f32>()?, 6.);
    assert_eq!(grad(grad(f))(&real)?.to_scalar::<f32>()?, 2.);
    Ok(())
}
