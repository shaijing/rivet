#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, PadMode, PaddingSide, Result, Tensor, TensorIndex,
    autograd::{grad, linearize_many},
};

const CPU: Device = Device::Cpu;

fn direct(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    directions: &[Tensor],
) -> Result<Vec<Vec<f64>>> {
    let x = directions
        .iter()
        .map(Tensor::zeros_like)
        .collect::<Result<Vec<_>>>()?;
    let (_, linear) = linearize_many(f, &x)?;
    let (out, stats) = linear.apply_with_stats(directions)?;
    assert!(stats.direct > 0);
    assert!(stats.local_transposes.is_empty(), "{stats:?}");
    assert_eq!(stats.basis_rows, 0);
    out.iter().map(Tensor::to_vec::<f64>).collect()
}

#[test]
fn views_gather_and_overlapping_windows_use_logical_coordinates() -> Result<()> {
    let d = Tensor::arange(1f64, 7., &CPU)?.reshape([3, 2])?.t()?;
    let ids = Tensor::from_slice(&[2i64, 0, 2], 3, &CPU)?;
    let out = direct(
        |args| {
            let x = &args[0];
            Ok(vec![
                x.slice(&[
                    TensorIndex::Ellipsis,
                    TensorIndex::Slice {
                        start: None,
                        stop: None,
                        step: -2,
                    },
                ])?,
                x.index_select(&ids, 1)?,
                x.gather(&ids.unsqueeze(0)?, 1)?,
                x.unfold(1, 2, 1)?.fold(1, 3, 1)?,
                x.narrow(0, 0, 0)?,
            ])
        },
        &[d],
    )?;
    assert_eq!(out[0], [5., 1., 6., 2.]);
    assert_eq!(out[1], [5., 1., 5., 6., 2., 6.]);
    assert_eq!(out[2], [5., 1., 5.]);
    assert_eq!(out[3], [1., 6., 5., 2., 8., 6.]);
    assert!(out[4].is_empty());
    Ok(())
}

#[test]
fn repeated_writes_distinguish_overwrite_and_accumulation() -> Result<()> {
    let d = Tensor::arange(1f64, 4., &CPU)?;
    let e = Tensor::arange(4f64, 7., &CPU)?;
    let ids = Tensor::from_slice(&[0i64, 2, 0], 3, &CPU)?;
    let nd = ids.unsqueeze(1)?;
    let out = direct(
        |args| {
            let (a, b) = (&args[0], &args[1]);
            Ok(vec![
                a.scatter(&ids, b, 0)?,
                a.scatter_nd(&nd, b, false)?,
                a.scatter_add(&ids, b, 0)?,
                a.index_add(&ids, b, 0)?,
                a.scatter_nd(&nd, b, true)?,
                a.gather_nd(&nd)?,
            ])
        },
        &[d, e],
    )?;
    for v in &out[..2] {
        assert_eq!(v, &[6., 2., 5.]);
    }
    for v in &out[2..5] {
        assert_eq!(v, &[11., 2., 8.]);
    }
    assert_eq!(out[5], [1., 3., 1.]);
    Ok(())
}

#[test]
fn masks_and_constant_padding_discard_inactive_directions() -> Result<()> {
    let mask = Tensor::from_slice(&[1u8, 0, 7, 0, 0, 0], [2, 3], &CPU)?;
    let d = Tensor::from_slice(&[2., f64::NAN, 4.], [1, 3], &CPU)?;
    let out = direct(
        |args| {
            let x = &args[0];
            Ok(vec![
                x.mask_select(&mask)?,
                x.masked_sum(&mask, Some(&[1]), false)?,
                x.masked_mean(&mask, Some(&[1]), true)?,
            ])
        },
        &[d],
    )?;
    assert_eq!(out, [vec![2., 4.], vec![6., 0.], vec![3., 0.]]);
    let d = Tensor::arange(1f64, 4., &CPU)?;
    let out = direct(
        |args| {
            let x = &args[0];
            let short = x.narrow(0, 0, 1)?;
            Ok(vec![
                x.pad_constant(&[(1, 1)], f64::NAN)?,
                x.pad(&[(2, 1)], PadMode::Reflect)?,
                Tensor::pad_sequence(&[&short, x], -1f64, PaddingSide::Left)?.0,
            ])
        },
        &[d],
    )?;
    assert_eq!(out[0], [0., 1., 2., 3., 0.]);
    assert_eq!(out[1], [3., 2., 1., 2., 3., 2.]);
    assert_eq!(out[2], [0., 0., 1., 1., 2., 3.]);
    Ok(())
}

#[test]
fn forward_over_reverse_maps_cotangents_without_local_transpose() -> Result<()> {
    let ids = Tensor::from_slice(&[2i64, 0, 2], [1, 3], &CPU)?;
    let mask = Tensor::from_slice(&[1u8, 0, 1], 3, &CPU)?;
    let d = Tensor::ones([2, 3], DType::F64, &CPU)?;
    let out = direct(
        |args| {
            let x = &args[0];
            Ok(vec![
                grad(|z| z.gather(&ids, 1)?.square()?.sum_all())(x)?,
                grad(|z| z.mask_select(&mask)?.square()?.sum_all())(x)?,
                grad(|z| z.pad(&[(1, 1)], PadMode::Edge)?.square()?.sum_all())(x)?,
                grad(|z| z.narrow(1, 0, 2)?.square()?.sum_all())(x)?,
            ])
        },
        &[d],
    )?;
    assert_eq!(out[0], [2., 0., 4., 0., 0., 0.]);
    assert_eq!(out[1], [2., 0., 2., 2., 0., 2.]);
    assert_eq!(out[2], [4., 2., 4., 4., 2., 4.]);
    assert_eq!(out[3], [2., 2., 0., 2., 2., 0.]);
    Ok(())
}

#[test]
fn padded_batch_uses_one_joint_rule_with_aliases_and_constants() -> Result<()> {
    let d = Tensor::from_slice(&[2f32, 3.], 2, &CPU)?;
    let fixed = Tensor::ones(4, DType::F32, &CPU)?;
    let (_, push) = rivet_core::autograd::linearize(
        |x| Tensor::pad_sequence(&[x, &fixed, x], f32::NAN, PaddingSide::Left).map(|v| v.0),
        &d,
    )?;
    let (actions, stats) = push.apply_with_stats(&[d])?;
    assert_eq!(stats.direct, 1);
    assert!(stats.local_transposes.is_empty());
    assert_eq!(stats.basis_rows, 0);
    assert_eq!(
        actions[0].to_vec::<f32>()?,
        [0., 0., 2., 3., 0., 0., 0., 0., 0., 0., 2., 3.]
    );
    Ok(())
}

#[test]
fn overwritten_nan_tangent_and_its_transpose() -> Result<()> {
    let ids = Tensor::from_slice(&[0i64, 2, 0], 3, &CPU)?;
    let base = Tensor::zeros(3, DType::F64, &CPU)?;
    let d = Tensor::from_slice(&[f64::NAN, 2., 5.], 3, &CPU)?;
    let (_, push) = linearize_many(
        |xs| {
            Ok(vec![
                base.scatter(&ids, &xs[0], 0)?,
                base.scatter_nd(&ids.unsqueeze(1)?, &xs[0], false)?,
            ])
        },
        std::slice::from_ref(&base),
    )?;
    for result in push.apply(std::slice::from_ref(&d))? {
        assert_eq!(result.to_vec::<f64>()?, [5., 0., 2.]);
    }
    let derivative = grad(|v| {
        let out = push.apply(std::slice::from_ref(v))?;
        out[0].add(&out[1])?.sum_all()
    });
    assert_eq!(derivative(&d)?.to_vec::<f64>()?, [0., 2., 2.]);
    Ok(())
}
