#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

fn assert_close(tensor: &Tensor, expected: &[f64]) -> Result<()> {
    let actual = tensor.to_dtype(DType::F64)?.to_vec::<f64>()?;
    assert_eq!(actual.len(), expected.len());
    let tol = if tensor.dtype() == DType::F32 {
        1e-6
    } else {
        1e-12
    };
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{a} != {b}");
    }
    Ok(())
}

#[test]
fn where_selects_before_reducing_broadcast_axes() -> Result<()> {
    let mask = Tensor::from_slice(&[0u8, 3, 1, 0, 2, 0], [3, 2], &CPU)?.t()?;
    let a = Tensor::from_slice(&[1f64, 2.], [2, 1], &CPU)?.require_grad()?;
    let b = Tensor::from_slice(&[3f64, 4., 5.], 3, &CPU)?.require_grad()?;
    let y = mask.where_cond(&a, &b)?;
    assert_close(&y.detach(), &[3., 1., 1., 2., 4., 5.])?;
    y.backward_with(&Tensor::from_slice(
        &[1f64, 2., 3., 4., 5., 6.],
        [2, 3],
        &CPU,
    )?)?;
    let da = a.grad()?.unwrap();
    let db = b.grad()?.unwrap();
    assert_eq!(da.shape(), a.shape());
    assert_eq!(db.shape(), b.shape());
    assert_close(&da, &[5., 4.])?;
    assert_close(&db, &[1., 5., 6.])?;
    assert!(mask.grad()?.is_none());
    Ok(())
}

#[test]
fn where_does_not_multiply_discarded_nan_by_zero() -> Result<()> {
    let a = Tensor::from_slice(&[1f32, f32::NAN], 2, &CPU)?.require_grad()?;
    let b = Tensor::from_slice(&[f32::NAN, 4.], 2, &CPU)?.require_grad()?;
    let mask = a.gt_scalar(0f32)?;
    assert!(!mask.requires_grad());
    let y = mask.where_cond(&a, &b)?;
    assert_close(&y.detach(), &[1., 4.])?;
    y.backward_with(&Tensor::from_slice(&[f32::NAN, 9.], 2, &CPU)?)?;
    let da = a.grad()?.unwrap().to_vec::<f32>()?;
    assert!(da[0].is_nan());
    assert_eq!(da[1], 0.);
    assert_close(&b.grad()?.unwrap(), &[0., 9.])?;

    let scalar = Tensor::full(2f32, (), &CPU)?;
    assert_close(&grad(|x| mask.where_cond(x, x)?.sum_all())(&scalar)?, &[2.])?;
    let empty = Tensor::zeros([0, 2], DType::U8, &CPU)?;
    assert_close(
        &grad(|x| empty.where_cond(x, &b)?.sum_all())(&scalar)?,
        &[0.],
    )?;
    Ok(())
}

#[test]
fn exp_and_log_save_only_the_required_values() -> Result<()> {
    let x = Tensor::from_slice(&[0f64, 1.], 2, &CPU)?;
    let x_ref = x.weak_storage();
    let (y, pb) = vjp(Tensor::exp, &x)?;
    let y_ref = y.weak_storage();
    drop((x, y));
    assert!(x_ref.upgrade().is_none());
    assert!(y_ref.upgrade().is_some());
    assert_close(
        &pb.apply(&Tensor::full(2f64, 2, &CPU)?)?,
        &[2., 2. * std::f64::consts::E],
    )?;
    drop(pb);
    assert!(y_ref.upgrade().is_none());

    let x = Tensor::from_slice(&[1f64, 2., 4., 8.], [2, 2], &CPU)?.t()?;
    let x_ref = x.weak_storage();
    let (y, pb) = vjp(Tensor::log, &x)?;
    let y_ref = y.weak_storage();
    drop((x, y));
    assert!(x_ref.upgrade().is_some());
    assert!(y_ref.upgrade().is_none());
    assert_close(
        &pb.apply(&Tensor::full(2f64, [2, 2], &CPU)?)?,
        &[2., 0.5, 1., 0.25],
    )?;
    drop(pb);
    assert!(x_ref.upgrade().is_none());
    Ok(())
}

#[test]
fn relu_zero_and_softmax_axis_rules() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_slice(&[-1f64, 0., -0., 2.], 4, &CPU)?
            .to_dtype(dtype)?
            .require_grad()?;
        let seed = Tensor::from_slice(&[f64::NAN, 1., 2., -3.], 4, &CPU)?.to_dtype(dtype)?;
        x.relu()?.backward_with(&seed)?;
        assert_close(&x.grad()?.unwrap(), &[0., 0., 0., -3.])?;
        let x = Tensor::from_slice(&[0f64, 0., 1000., -1000.], [2, 2], &CPU)?
            .to_dtype(dtype)?
            .t()?
            .require_grad()?;
        let y = x.softmax(0)?;
        let seed = Tensor::from_slice(&[1f64, 3., 4., 2.], [2, 2], &CPU)?
            .to_dtype(dtype)?
            .t()?;
        y.backward_with(&seed)?;
        let g = x.grad()?.unwrap();
        assert_close(&g, &[-0.5, 0., 0.5, 0.])?;
        assert_close(&g.sum(0)?, &[0., 0.])?;
        assert!(!no_grad(|| x.softmax(1))?.requires_grad());
        let empty = Tensor::zeros([2, 0, 3], dtype, &CPU)?;
        assert_eq!(
            grad(|x| x.softmax(1)?.sum_all())(&empty)?.shape(),
            empty.shape()
        );
    }
    Ok(())
}
