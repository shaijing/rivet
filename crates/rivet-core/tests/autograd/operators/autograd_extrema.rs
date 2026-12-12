#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, grad_wrt, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn extrema_share_ties_and_preserve_nonfinite_seeds() -> Result<()> {
    let x = Tensor::from_slice(
        &[2., 3., 3., f64::INFINITY, 0., f64::INFINITY],
        [2, 3],
        &CPU,
    )?
    .require_grad()?;
    let g = Tensor::from_slice(&[4., f64::INFINITY], 2, &CPU)?;
    x.max(1)?.backward_with(&g)?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f64>()?,
        [0., 2., 2., f64::INFINITY, 0., f64::INFINITY]
    );
    let h = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], [3, 2], &CPU)?.t()?;
    let out = grad(|s| vjp(|a| a.max(1), &x)?.1.apply(s)?.mul(&h)?.sum_all())(&g)?;
    assert_eq!(out.to_vec::<f64>()?, [4., 4.]);
    let empty = Tensor::zeros([0, 3], DType::F64, &CPU)?;
    assert_eq!(grad(|a| a.max(1)?.sum_all())(&empty)?.dims(), [0, 3]);
    assert!(empty.max(0).is_err());
    Ok(())
}

#[test]
fn pair_alias_and_bound_selection() -> Result<()> {
    let x = Tensor::from_slice(&[-1f64, 0., 1., 2.], 4, &CPU)?;
    let lo = Tensor::full(0f64, (), &CPU)?;
    let hi = Tensor::full(1f64, 1, &CPU)?;
    let grads = grad_wrt(
        |p| p[0].clamp_tensor(Some(&p[1]), Some(&p[2]))?.sum_all(),
        [2, 1, 0],
    )?(&[x.clone(), lo, hi])?;
    assert_eq!(grads[0].to_vec::<f64>()?, [1.]);
    assert_eq!(grads[1].to_scalar::<f64>()?, 1.);
    assert_eq!(grads[2].to_vec::<f64>()?, [0., 1., 1., 0.]);
    assert_eq!(
        grad(|z| z.maximum_scalar(0f64)?.sum_all())(&x)?.to_vec::<f64>()?,
        [0., 0.5, 1., 1.]
    );
    assert_eq!(
        grad(|z| z.minimum(z)?.sum_all())(&x)?.to_vec::<f64>()?,
        [1.; 4]
    );
    assert!(x.clamp_tensor(None, None).is_err());
    Ok(())
}
