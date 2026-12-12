#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, no_grad, vjp},
};
const CPU: Device = Device::Cpu;
#[test]
fn masked_means_count_nonzero_bytes_and_skip_invalid_values() -> Result<()> {
    let x = Tensor::from_slice(&[1., f64::NAN, 3.], [1, 3], &CPU)?.require_grad()?;
    let m = Tensor::from_slice(&[0u8, 2, 0, 0, 1, 7], [3, 2], &CPU)?.t()?;
    let y = x.masked_mean(&m, Some(&[1]), false)?;
    assert_eq!(y.detach().to_vec::<f64>()?, [3., 2.]);
    y.backward_with(&Tensor::from_slice(&[2f64, 4.], 2, &CPU)?)?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, [2., 0., 4.]);
    let dx = grad(|z| z.masked_sum(&m, None, false))(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, [1., 0., 2.]);
    assert!(!no_grad(|| x.mask_select(&m))?.requires_grad());
    let none = Tensor::zeros([0, 3], DType::U8, &CPU)?;
    assert_eq!(
        grad(|z| z.masked_mean(&none, None, false))(&x)?.to_vec::<f64>()?,
        [0.; 3]
    );
    Ok(())
}
#[test]
fn mask_select_has_a_linear_adjoint() -> Result<()> {
    let x = Tensor::ones([2, 3], DType::F64, &CPU)?;
    let h = Tensor::arange(1f64, 7., &CPU)?.reshape([3, 2])?.t()?;
    let mask = Tensor::from_slice(&[1u8, 0, 1], 3, &CPU)?;
    let output = grad(|g| {
        vjp(|t| t.mask_select(&mask), &x)?
            .1
            .apply(g)?
            .mul(&h)?
            .sum_all()
    })(&Tensor::ones(4, DType::F64, &CPU)?)?;
    assert_eq!(output.to_vec::<f64>()?, [1., 5., 2., 6.]);
    let all = Tensor::ones([2, 3], DType::U8, &CPU)?;
    let z = Tensor::full(1f64, (), &CPU)?;
    assert_eq!(
        grad(|t| t.mask_select(&all)?.sum_all())(&z)?.to_scalar::<f64>()?,
        6.
    );
    Ok(())
}
