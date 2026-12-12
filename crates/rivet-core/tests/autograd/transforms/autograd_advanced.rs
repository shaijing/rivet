#![cfg(feature = "autograd")]

use rivet_core::{
    AdvancedIndex::{Basic, Tensor as Array},
    DType, Device, Result, Tensor,
    TensorIndex::{Ellipsis, Slice},
    autograd::{grad, grad_wrt, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn gather_nd_accumulates_in_logical_order() -> Result<()> {
    let input = Tensor::arange(0f64, 12., &CPU)?
        .reshape([2, 3, 2])?
        .transpose(0, 1)?;
    let indexes = Tensor::from_slice(&[1i64, 0, 1, 1, 0, 1], [2, 3], &CPU)?.t()?;
    let (_, pb) = vjp(|x| x.gather_nd(&indexes), &input)?;
    let g = Tensor::arange(1f64, 7., &CPU)?.reshape([2, 3])?.t()?;
    assert_eq!(
        pb.apply(&g)?.to_vec::<f64>()?,
        [2., 5., 0., 0., 0., 0., 4., 10., 0., 0., 0., 0.]
    );
    let empty = Tensor::zeros([2, 0], DType::I64, &CPU)?;
    assert_eq!(
        grad(|x| x.gather_nd(&empty)?.sum_all())(&input)?.to_vec::<f64>()?,
        [2.; 12]
    );
    let direction = Tensor::ones(input.shape(), input.dtype(), &CPU)?;
    let second = grad(|x| {
        grad(|t| t.gather_nd(&indexes)?.square()?.sum_all())(x)?
            .mul(&direction)?
            .sum_all()
    });
    assert_eq!(
        second(&input)?.to_vec::<f64>()?,
        [2., 2., 0., 0., 0., 0., 4., 4., 0., 0., 0., 0.]
    );
    Ok(())
}

#[test]
fn nd_and_select_overwrites_track_last_source_only() -> Result<()> {
    let base = Tensor::arange(1f64, 7., &CPU)?.reshape([3, 2])?;
    let source = Tensor::ones([3, 1], DType::F64, &CPU)?;
    let ids = Tensor::from_slice(&[0i64, 2, 0], 3, &CPU)?;
    for add in [false, true] {
        let dx = grad_wrt(
            |p| {
                p[0].scatter_nd(&ids.unsqueeze(1)?, &p[1], add)?
                    .mul(&base)?
                    .sum_all()
            },
            [0, 1],
        )?;
        let result = dx(&[base.clone(), source.clone()])?;
        assert_eq!(
            result[0].to_vec::<f64>()?,
            if add {
                [1., 2., 3., 4., 5., 6.]
            } else {
                [0., 0., 3., 4., 0., 0.]
            }
        );
        assert_eq!(
            result[1].to_vec::<f64>()?,
            if add { [3., 11., 3.] } else { [0., 11., 3.] }
        );
    }
    let update = |x: &Tensor| x.select_assign(&ids, x, 0)?.mul(&base)?.sum_all();
    assert_eq!(
        grad(update)(&base)?.to_vec::<f64>()?,
        [0., 0., 8., 10., 1., 2.]
    );
    assert!(
        base.require_grad()?
            .select_assign(&Tensor::full(3i64, 1, &CPU)?, &source, 0)
            .is_err()
    );
    Ok(())
}

#[test]
fn reverse_slice_update_separates_source_and_destination() -> Result<()> {
    let base = Tensor::arange(1f32, 7., &CPU)?.reshape([3, 2])?;
    let reverse = Slice {
        start: None,
        stop: None,
        step: -2,
    };
    let source = Tensor::full(2f32, (), &CPU)?
        .broadcast_as([2, 2])?
        .require_grad()?;
    base.slice_assign(&[reverse], &source)?
        .backward_with(&base)?;
    assert_eq!(source.grad()?.unwrap().to_vec::<f32>()?, [5., 6., 1., 2.]);
    let (_, pull) = vjp(|t| t.slice_fill(&[reverse], 3f32), &base)?;
    assert_eq!(
        pull.apply(&base)?.to_vec::<f32>()?,
        [0., 0., 3., 4., 0., 0.]
    );
    let empty = Tensor::full(5f32, (), &CPU)?.require_grad()?;
    base.slice_assign(
        &[Slice {
            start: Some(0),
            stop: Some(0),
            step: 1,
        }],
        &empty,
    )?
    .sum_all()?
    .backward()?;
    assert_eq!(empty.grad()?.unwrap().to_scalar::<f32>()?, 0.);
    Ok(())
}

#[test]
fn mixed_mask_and_array_keeps_repeated_edges_and_releases_inputs() -> Result<()> {
    let x = Tensor::arange(1f64, 13., &CPU)?.reshape([2, 3, 2])?;
    let mask = Tensor::from_slice(&[1u8, 0, 0, 0, 1, 0], [2, 3], &CPU)?;
    let ids = Tensor::from_slice(&[1i64, 0, 1], [3, 1], &CPU)?;
    let keys = [Array(&mask), Basic(Ellipsis), Array(&ids)];
    let weak = [x.weak_storage(), mask.weak_storage(), ids.weak_storage()];
    let (y, pb) = vjp(|t| t.advanced_index(&keys), &x)?;
    assert_eq!(y.to_vec::<f64>()?, [2., 10., 1., 9., 2., 10.]);
    drop((x, mask, ids));
    assert!(weak.iter().all(|storage| storage.upgrade().is_none()));
    let ones = Tensor::ones([3, 2], DType::F64, &CPU)?;
    let old = pb.apply(&ones)?;
    assert_eq!(
        old.to_vec::<f64>()?,
        [1., 2., 0., 0., 0., 0., 0., 0., 1., 2., 0., 0.]
    );
    assert!(pb.apply(&ones.t()?).is_err());
    assert_eq!(
        pb.apply(&ones.neg()?)?.to_vec::<f64>()?,
        old.neg()?.to_vec::<f64>()?
    );
    Ok(())
}
