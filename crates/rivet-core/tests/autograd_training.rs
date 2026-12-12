#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad_wrt, no_grad, value_and_grad_wrt},
};
const CPU: Device = Device::Cpu;

fn check(t: &Tensor, expected: &[f64]) -> Result<()> {
    let values = t.to_vec::<f64>()?;
    assert_eq!(values.len(), expected.len());
    for (a, b) in values.iter().zip(expected) {
        assert!((a - b).abs() < 1e-11, "{a} != {b}");
    }
    Ok(())
}

#[test]
fn matrix_and_vector_pullbacks_restore_input_shapes() -> Result<()> {
    let a = Tensor::from_slice(&[1., 2., 3., 4., 5., 6.], [2, 3], &CPU)?.require_grad()?;
    let v = Tensor::from_slice(&[2., 3., 4.], 3, &CPU)?.require_grad()?;
    let seed = Tensor::from_slice(&[2., -1.], 2, &CPU)?;
    let y = a.matmul(&v)?;
    assert_eq!(y.dims(), [2]);
    y.backward_with(&seed)?;
    check(&a.grad()?.unwrap(), &[4., 6., 8., -2., -3., -4.])?;
    check(&v.grad()?.unwrap(), &[-2., -1., 0.])?;
    let f = grad_wrt(|p| p[0].matmul(&p[1].t()?)?.mul(&seed)?.sum_all(), [0, 1])?;
    let grads = f(&[v.clone(), a.clone()])?;
    check(&grads[0], &[-2., -1., 0.])?;
    check(&grads[1], &[4., 6., 8., -2., -3., -4.])?;
    v.zero_grad()?;
    v.matmul(&v)?.backward()?;
    check(&v.grad()?.unwrap(), &[4., 6., 8.])?;
    Ok(())
}

#[test]
fn batched_matrix_pullback_handles_noncontiguous_seed_and_empty_batches() -> Result<()> {
    let a = Tensor::ones([2, 1, 3, 4], DType::F64, &CPU)?.require_grad()?;
    let b = Tensor::ones([1, 5, 4, 2], DType::F64, &CPU)?.require_grad()?;
    let seed = Tensor::ones([2, 5, 2, 3], DType::F64, &CPU)?.t()?;
    let out = a.broadcast_matmul(&b)?;
    assert_eq!(out.dims(), [2, 5, 3, 2]);
    out.backward_with(&seed)?;
    check(&a.grad()?.unwrap(), &[10.; 24])?;
    check(&b.grad()?.unwrap(), &[6.; 40])?;
    let x = Tensor::ones([0, 3, 4], DType::F64, &CPU)?.require_grad()?;
    let v = Tensor::ones(4, DType::F64, &CPU)?.require_grad()?;
    x.broadcast_matmul(&v)?.sum_all()?.backward()?;
    check(&v.grad()?.unwrap(), &[0.; 4])?;
    assert_eq!(x.grad()?.unwrap().shape(), x.shape());
    Ok(())
}

#[test]
fn linear_regression_matches_closed_form_and_releases_old_parameters() -> Result<()> {
    let x = Tensor::from_slice(&[1., 2., 2., -1., 0., 1.], [3, 2], &CPU)?;
    let y = Tensor::from_slice(&[1., 1., 1., -1., 2., 0.], [3, 2], &CPU)?;
    let mut params = [
        Tensor::from_slice(&[1., -1., 2., 0.], [2, 2], &CPU)?.require_grad()?,
        Tensor::from_slice(&[1., -1.], 2, &CPU)?.require_grad()?,
    ];
    let loss = |p: &[Tensor]| {
        x.matmul(&p[0])?
            .broadcast_add(&p[1])?
            .sub(&y)?
            .square()?
            .mean_all()
    };
    let evaluate = value_and_grad_wrt(loss, [0, 1])?;
    let mut last = f64::INFINITY;
    for step in 0..12 {
        let (value, grad) = evaluate(&params)?;
        assert!(params.iter().all(|t| t.grad().unwrap().is_none()));
        let v = value.to_scalar::<f64>()?;
        assert!(v < last);
        last = v;
        if step == 0 {
            // 2 * Xᵀ R / 6 and 2 * column_sum(R) / 6
            check(&value, &[40. / 6.])?;
            check(&grad[0], &[5. / 3., -7. / 3., 11. / 3., -5. / 3.])?;
            check(&grad[1], &[2., -2.])?;
        }
        let objective = loss(&params)?;
        objective.backward()?;
        let old = objective.weak_storage();
        drop(objective);
        assert!(old.upgrade().is_none());
        for (param, g) in params.iter_mut().zip(grad) {
            let dx = param.grad()?.unwrap();
            check(&dx, &g.to_vec::<f64>()?)?;
            let previous = param.weak_storage();
            *param = no_grad(|| param.sub(&dx.mul_scalar(0.05f64)?))?.require_grad()?;
            assert!(param.is_leaf() && param.grad()?.is_none());
            assert!(previous.upgrade().is_none());
        }
    }
    Ok(())
}
