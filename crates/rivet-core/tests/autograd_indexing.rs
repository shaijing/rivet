#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    TensorIndex::{Ellipsis, Index, NewAxis, Slice},
    autograd::{grad, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn sliced_noncontiguous_input_uses_logical_coordinates() -> Result<()> {
    let x = Tensor::arange(0f64, 24., &CPU)?
        .reshape([4, 6])?
        .narrow(0, 1, 3)?
        .transpose(0, 1)?
        .require_grad()?;
    let y = x.narrow(0, 1, 4)?.slice(&[
        NewAxis,
        Slice {
            start: None,
            stop: None,
            step: -2,
        },
        Ellipsis,
        Index(-2),
    ])?;
    assert_eq!(y.dims(), [1, 2]);
    assert!(!y.same_storage(&x));
    assert_eq!(y.detach().to_vec::<f64>()?, [16., 14.]);
    y.backward_with(&Tensor::from_slice(&[2f64, 3.], [1, 2], &CPU)?)?;
    x.get(0)?.sum_all()?.backward()?;
    x.get_on_dim(1, 0)?.sum_all()?.backward()?;
    let g = x.grad()?.unwrap();
    assert_eq!(g.dims(), x.dims());
    assert_eq!(
        g.to_vec::<f64>()?,
        [
            2., 1., 1., 1., 0., 0., 1., 3., 0., 1., 0., 0., 1., 2., 0., 1., 0., 0.
        ]
    );
    let full = no_grad(|| x.narrow(0, 0, 6))?;
    assert!(!full.requires_grad() && full.same_storage(&x));
    Ok(())
}

#[test]
fn diagonal_selects_axes_in_a_chain_without_saving_parent_values() -> Result<()> {
    let x = Tensor::ones([2, 3, 4], DType::F32, &CPU)?.require_grad()?;
    let d = x.diagonal(-1, 2, 1)?;
    assert_eq!(d.dims(), [2, 3]);
    assert!(x.same_storage(&d));
    let seed = Tensor::arange(1f32, 7., &CPU)?.reshape([3, 2])?.t()?;
    d.backward_with(&seed)?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f32>()?,
        [
            0., 1., 0., 0., 0., 0., 3., 0., 0., 0., 0., 5., 0., 2., 0., 0., 0., 0., 4., 0., 0., 0.,
            0., 6.
        ]
    );
    let storage = x.weak_storage();
    let (_, pb) = vjp(|t| t.transpose(1, 2)?.diagonal(1, 2, 1)?.sum_all(), &x)?;
    drop((d, x));
    assert!(storage.upgrade().is_none());
    assert_eq!(pb.apply_scalar()?.sum_all()?.to_scalar::<f32>()?, 6.);
    Ok(())
}

#[test]
fn empty_views_preserve_zero_gradient_and_scalar_indexing() -> Result<()> {
    let x = Tensor::ones([2, 3], DType::F32, &CPU)?.require_grad()?;
    let empty = x.slice(&[
        Ellipsis,
        Slice {
            start: Some(0),
            stop: Some(2),
            step: -1,
        },
    ])?;
    empty.sum_all()?.backward()?;
    for y in [
        x.narrow(1, 3, 0)?,
        x.diagonal(isize::MIN, 0, 1)?,
        x.unfold(1, 0, 1)?,
        x.index_select(&Tensor::zeros(0, DType::I64, &CPU)?, 0)?,
    ] {
        assert_eq!(y.elem_count(), 0);
        y.sum_all()?.backward()?;
    }
    assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, [0.; 6]);
    x.slice(&[Index(-1), Index(1)])?.backward()?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f32>()?,
        [0., 0., 0., 0., 1., 0.]
    );
    Ok(())
}

#[test]
fn partial_gather_and_index_select_accumulate_repeated_indices() -> Result<()> {
    let x = Tensor::ones([3, 4], DType::F64, &CPU)?.require_grad()?;
    let ids = Tensor::from_slice(&[2i64, 3, 2, 0, 0, 3], [3, 2], &CPU)?.t()?;
    let y = x.gather(&ids, 1)?;
    let seed = Tensor::arange(1f64, 7., &CPU)?.reshape([3, 2])?.t()?;
    assert_eq!(y.dims(), [2, 3]);
    y.backward_with(&seed)?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f64>()?,
        [5., 0., 4., 0., 4., 0., 0., 8., 0., 0., 0., 0.]
    );
    assert!(ids.grad()?.is_none());
    // Public scatter_add keeps its existing strict non-index axis checks.
    assert!(x.detach().scatter_add(&ids, &seed, 1).is_err());
    let row = ids.get(0)?;
    x.zero_grad()?;
    let selected = x.index_select(&row, 0)?;
    selected.sum_all()?.backward()?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f64>()?,
        [1., 1., 1., 1., 0., 0., 0., 0., 2., 2., 2., 2.]
    );
    Ok(())
}

#[test]
fn overlapping_and_gapped_windows_follow_fold() -> Result<()> {
    let x = Tensor::ones(3, DType::F64, &CPU)?;
    let derivative = grad(|v| v.unfold(0, 2, 1)?.sum_all());
    assert_eq!(derivative(&x)?.to_vec::<f64>()?, [1., 2., 1.]);
    let x = Tensor::ones([2, 5], DType::F64, &CPU)?;
    let (windows, pb) = vjp(|v| v.unfold(1, 2, 3), &x)?;
    let g = Tensor::ones(windows.shape(), DType::F64, &CPU)?;
    assert_eq!(
        pb.apply(&g)?.to_vec::<f64>()?,
        [1., 1., 0., 1., 1., 1., 1., 0., 1., 1.]
    );
    let dx = grad(|v| {
        v.broadcast_as([2, 5])?
            .unfold(1, 3, 1)?
            .diagonal(0, 1, 2)?
            .sum_all()
    });
    assert_eq!(
        dx(&Tensor::ones([1, 5], DType::F64, &CPU)?)?.to_vec::<f64>()?,
        [2., 0., 2., 0., 2.]
    );
    Ok(())
}

#[test]
fn inactive_axes_do_not_overflow_or_retain_large_index_allocations() -> Result<()> {
    let input = Tensor::ones([1, 2], DType::F32, &CPU)?
        .broadcast_as([2, 2])?
        .require_grad()?;
    // The forward layout has zero stride on axis zero. Its logical backward
    // strides would overflow for this step, which only creates one window.
    input.unfold(0, 1, usize::MAX)?.sum_all()?.backward()?;
    assert_eq!(input.grad()?.unwrap().to_vec::<f32>()?, [1., 1., 0., 0.]);
    let ids = Tensor::arange(0i64, 128, &CPU)?.narrow(0, 0, 0)?;
    let backing = ids.weak_storage();
    let selected = input.index_select(&ids, 0)?;
    drop(ids);
    assert!(backing.upgrade().is_none());
    input.zero_grad()?;
    selected.sum_all()?.backward()?;
    assert_eq!(input.grad()?.unwrap().to_vec::<f32>()?, [0.; 4]);
    Ok(())
}
