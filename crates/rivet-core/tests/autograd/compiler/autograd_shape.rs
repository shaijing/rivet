#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{grad, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn reduction_axes_keepdim_and_noncontiguous_seed() -> Result<()> {
    let x = Tensor::ones([2, 3, 4, 5], DType::F64, &CPU)?.require_grad()?;
    let upstream = Tensor::arange(1i32, 16, &CPU)?
        .to_dtype(DType::F64)?
        .reshape([5, 3])?
        .transpose(0, 1)?;
    for keep in [false, true] {
        let seed = if keep {
            upstream.unsqueeze_dims(&[0, 2])?
        } else {
            upstream.clone()
        };
        let sum = x.sum_dims(&[-2, 0], keep)?;
        assert_eq!(sum.shape(), seed.shape());
        sum.backward_with(&seed)?;
        let expected = upstream.unsqueeze_dims(&[0, 2])?.broadcast_as(x.shape())?;
        assert_eq!(
            x.grad()?.unwrap().to_vec::<f64>()?,
            expected.to_vec::<f64>()?
        );
        x.zero_grad()?;
        let mean = x.mean_dims(&[-2, 0], keep)?;
        mean.backward_with(&seed)?;
        assert_eq!(
            x.grad()?.unwrap().to_vec::<f64>()?,
            expected.div_scalar(8f64)?.to_vec::<f64>()?
        );
        x.zero_grad()?;
    }
    assert!(matches!(
        x.sum_dims(&[0, -4], false),
        Err(Error::DuplicateAxis { .. })
    ));
    assert!(matches!(
        x.mean_dims(&[4], false),
        Err(Error::InvalidAxis { .. })
    ));
    Ok(())
}

#[test]
fn mean_and_sum_compose_without_double_accumulation() -> Result<()> {
    let x = Tensor::ones([2, 3, 4], DType::F32, &CPU)?;
    for y in [
        grad(Tensor::mean_all)(&x)?,
        grad(|t| t.mean_keepdim(1)?.mean(0)?.mean_dims(&[-1, 0], false))(&x)?,
        grad(|t| t.mean_dims(&[0, 1, 2], false))(&x)?,
    ] {
        assert_eq!(y.dims(), x.dims());
        assert_eq!(y.to_vec::<f32>()?, [1f32 / 24.; 24]);
    }
    let y = grad(|t| {
        t.sum_keepdim(1)?
            .sum(0)?
            .sum_dims(&[1, 0], true)?
            .squeeze_all()
    })(&x)?;
    assert_eq!(y.to_vec::<f32>()?, [1.; 24]);
    Ok(())
}

#[test]
fn empty_axes_and_empty_groups() -> Result<()> {
    let x = Tensor::zeros([3, 0, 2], DType::F32, &CPU)?.require_grad()?;
    for y in [
        x.sum_dims(&[1], false)?,
        x.sum_dims(&[0, -2], true)?,
        x.mean_dims(&[0, 2], false)?,
    ] {
        y.backward_with(&y.ones_like()?)?;
        let g = x.grad()?.unwrap();
        assert_eq!(g.dims(), x.dims());
        assert_eq!(g.elem_count(), 0);
        x.zero_grad()?;
    }
    assert!(matches!(x.mean(1), Err(Error::EmptyReduction { .. })));
    assert!(matches!(
        x.mean_dims(&[0, 1], true),
        Err(Error::EmptyReduction { .. })
    ));
    assert!(matches!(x.mean_all(), Err(Error::EmptyReduction { .. })));
    let scalar = Tensor::full(3f64, (), &CPU)?.require_grad()?;
    assert_eq!(scalar.sum_dims(&[], false)?.id(), scalar.id());
    assert_eq!(scalar.mean_dims(&[], true)?.id(), scalar.id());
    scalar.mean_all()?.backward()?;
    assert_eq!(scalar.grad()?.unwrap().to_scalar::<f64>()?, 1.);
    Ok(())
}

#[test]
fn inverse_permutations_and_reshape_materialization() -> Result<()> {
    let x = Tensor::ones([2, 3, 4], DType::F32, &CPU)?.require_grad()?;
    let view = x.permute(&[2, 0, 1])?;
    assert!(x.same_storage(&view));
    let materialized = view.reshape_infer(&[-1, 3])?;
    assert!(!x.same_storage(&materialized));
    assert!(matches!(view.view([8, 3]), Err(Error::IncompatibleView)));
    let upstream = Tensor::arange(0i32, 24, &CPU)?
        .to_dtype(DType::F32)?
        .reshape([3, 8])?
        .transpose(0, 1)?;
    materialized.backward_with(&upstream)?;
    let expected = upstream.reshape([4, 2, 3])?.permute(&[1, 2, 0])?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f32>()?,
        expected.to_vec::<f32>()?
    );
    x.zero_grad()?;
    let view = x.view([6, 4])?.unsqueeze(1)?.squeeze_dims(&[-2])?.t()?;
    assert!(x.same_storage(&view));
    view.backward_with(&upstream.reshape([4, 6])?)?;
    let expected = upstream.reshape([4, 6])?.t()?.reshape(x.shape())?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f32>()?,
        expected.to_vec::<f32>()?
    );
    Ok(())
}

#[test]
fn copy_preserves_logical_gradient_but_not_source_lifetime() -> Result<()> {
    let x = Tensor::arange(0i32, 12, &CPU)?
        .to_dtype(DType::F64)?
        .reshape([3, 4])?
        .transpose(0, 1)?;
    let weak = x.weak_storage();
    let (out, pb) = vjp(
        |t| {
            t.copy()?
                .contiguous()?
                .copy_to(&CPU)?
                .force_contiguous()?
                .flatten_all()
        },
        &x,
    )?;
    assert!(!x.same_storage(&out));
    drop(x);
    assert!(weak.upgrade().is_none());
    let dx = pb.apply(&out)?;
    assert_eq!(dx.dims(), [4, 3]);
    assert_eq!(dx.to_vec::<f64>()?, out.to_vec::<f64>()?);

    let leaf = out.require_grad()?;
    let copies = Tensor::copy_many_to(&[leaf.clone(), leaf.clone()], &CPU)?;
    copies[0].add(&copies[1])?.sum_all()?.backward()?;
    assert_eq!(leaf.grad()?.unwrap().to_vec::<f64>()?, [2.; 12]);
    assert_eq!(leaf.contiguous()?.id(), leaf.id());
    assert_eq!(leaf.to_device(&CPU)?.id(), leaf.id());
    assert!(!no_grad(|| leaf.reshape(leaf.shape()))?.requires_grad());
    Ok(())
}
