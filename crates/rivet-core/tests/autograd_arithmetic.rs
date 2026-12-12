#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

fn gradient(x: &Tensor) -> Result<Tensor> {
    let g = x.grad()?.expect("reachable leaf");
    assert_eq!(g.shape(), x.shape());
    assert_eq!(g.dtype(), x.dtype());
    assert!(!g.requires_grad());
    Ok(g)
}

#[test]
fn binary_gradients_reduce_once_per_expansion() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_slice(&[2f64, 4.], [2, 1], &CPU)?
            .to_dtype(dtype)?
            .require_grad()?;
        let y = Tensor::from_slice(&[1f64, 2., 4.], 3, &CPU)?
            .to_dtype(dtype)?
            .require_grad()?;
        let z = x
            .broadcast_mul(&y)?
            .broadcast_sub(&x.broadcast_div(&y)?)?
            .broadcast_add(&y)?;
        assert_eq!(z.dims(), [2, 3]);
        z.sum_all()?.backward()?;
        assert_eq!(
            gradient(&x)?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            [5.25; 2]
        );
        assert_eq!(
            gradient(&y)?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            [14., 9.5, 8.375]
        );
        let difference = x.broadcast_sub(&y)?;
        x.zero_grad()?;
        y.zero_grad()?;
        difference.sum_all()?.backward()?;
        assert_eq!(
            gradient(&x)?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            [3.; 2]
        );
        assert_eq!(
            gradient(&y)?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            [-2.; 3]
        );
    }
    Ok(())
}

#[test]
fn multiple_expansions_and_strided_seed() -> Result<()> {
    let x = Tensor::ones([2, 1, 2], DType::F64, &CPU)?;
    let (y, pb) = vjp(|t| t.expand([2, 3, 2])?.broadcast_left(4), &x)?;
    assert!(x.same_storage(&y));
    let seed = Tensor::arange(0f64, 48., &CPU)?
        .reshape([2, 3, 2, 4])?
        .permute(&[3, 0, 1, 2])?;
    let dx = pb.apply(&seed)?;
    assert_eq!(dx.dims(), x.dims());
    assert_eq!(dx.to_vec::<f64>()?, [114., 162., 402., 450.]);
    let s = Tensor::full(2f32, (), &CPU)?.require_grad()?;
    s.broadcast_as([4, 3, 2])?.sum_all()?.backward()?;
    assert_eq!(gradient(&s)?.to_scalar::<f32>()?, 24.);
    Ok(())
}

#[test]
fn singleton_broadcast_to_zero() -> Result<()> {
    let x = Tensor::ones([2, 1, 3], DType::F32, &CPU)?.require_grad()?;
    let y = Tensor::ones([0, 3], DType::F32, &CPU)?.require_grad()?;
    x.broadcast_mul(&y)?.sum_all()?.backward()?;
    assert_eq!(gradient(&x)?.to_vec::<f32>()?, [0.; 6]);
    assert_eq!(gradient(&y)?.elem_count(), 0);
    Ok(())
}

#[test]
fn mixed_scalars_negation_and_repeated_edges() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 4.], 2, &CPU)?;
    let dx = grad(|x| {
        let a = x
            .mul_scalar(2f64)?
            .add_scalar(5f64)?
            .rsub_scalar(7f64)?
            .div_scalar(2f64)?;
        a.sub(&x.rdiv_scalar(8f64)?)?
            .neg()?
            .sub_scalar(3f64)?
            .sum_all()
    })(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, [-1., 0.5]);
    for dx in [
        grad(|t| t.div(t)?.sum_all())(&x)?,
        grad(|t| t.sub(t)?.sum_all())(&x)?,
    ] {
        assert_eq!(dx.to_vec::<f64>()?, [0.; 2]);
    }
    let tracked = x.require_grad()?;
    assert!(!no_grad(|| tracked.mul_scalar(3f64)?.neg()?.broadcast_left(4))?.requires_grad());
    Ok(())
}

#[test]
fn division_saves_only_needed_values_and_preserves_ieee_behavior() -> Result<()> {
    let x = Tensor::ones(2, DType::F64, &CPU)?.require_grad()?;
    let y = Tensor::from_slice(&[0f64, -0.], 2, &CPU)?;
    let result = x.div(&y)?;
    assert!(x.is_storage_unique());
    assert!(!y.is_storage_unique());
    result.sum_all()?.backward()?;
    assert_eq!(
        gradient(&x)?.to_vec::<f64>()?,
        [f64::INFINITY, f64::NEG_INFINITY]
    );
    drop(result);
    assert!(y.is_storage_unique());
    let dy = grad(|t| x.div(t)?.sum_all())(&y)?;
    assert_eq!(dy.to_vec::<f64>()?, [f64::NEG_INFINITY; 2]);
    let big = Tensor::full(1e200f64, (), &CPU)?;
    let dbig = grad(|t| big.div(t))(&big)?;
    assert_eq!(dbig.to_scalar::<f64>()?, -1e-200);
    Ok(())
}
