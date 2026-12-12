#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn ordered_values_reuse_stable_positions_and_leave_indices_discrete() -> Result<()> {
    let nan = f64::NAN;
    let x =
        Tensor::from_slice(&[3., 2., 3., 1., nan, 0., nan, 1.], [2, 4], &CPU)?.require_grad()?;
    let (values, ids) = x.sort_with_indices(1, true)?;
    assert_eq!(ids.to_vec::<i64>()?, [0, 2, 1, 3, 3, 1, 0, 2]);
    assert!(!ids.requires_grad() && ids.grad()?.is_none());
    assert!(!x.argsort(1, true)?.requires_grad());
    assert!(!x.argtopk(3, 1, false, false)?.requires_grad());
    assert!(!no_grad(|| x.sort(1, true))?.requires_grad());
    assert!(x.is_storage_unique());
    let seed = Tensor::arange(1f64, 9., &CPU)?.reshape([2, 4])?;
    values.backward_with(&seed)?;
    let snapshot = x.grad()?.unwrap();
    assert_eq!(snapshot.to_vec::<f64>()?, [1., 3., 2., 4., 7., 6., 8., 5.]);
    let (_, pull) = vjp(|t| t.sort(1, true), &x)?;
    assert_eq!(
        pull.apply(&seed)?.to_vec::<f64>()?,
        snapshot.to_vec::<f64>()?
    );
    let (selected, ids) = x.topk_with_indices(2, 1, true, false)?;
    assert_eq!(ids.to_vec::<i64>()?, [0, 2, 1, 3]);
    selected.sum_all()?.backward()?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f64>()?,
        [2., 3., 3., 4., 7., 7., 8., 6.]
    );
    assert_eq!(snapshot.to_vec::<f64>()?, [1., 3., 2., 4., 7., 6., 8., 5.]);
    assert_eq!(
        grad(|t| t.topk(0, 1, true, true)?.sum_all())(&x)?.to_vec::<f64>()?,
        [0.; 8]
    );
    Ok(())
}

#[test]
fn indexed_extrema_and_lower_median_route_to_one_input() -> Result<()> {
    let x = Tensor::from_slice(&[5., 5., 1., 1., 2., f64::NAN, 1., f64::NAN], [2, 4], &CPU)?
        .require_grad()?;
    for keep in [true, false] {
        for (op, position) in [
            (
                Tensor::max_with_indices as fn(&Tensor, usize, bool) -> Result<(Tensor, Tensor)>,
                0,
            ),
            (Tensor::min_with_indices, 2),
            (Tensor::median_with_indices, 3),
        ] {
            let (y, i) = op(&x, 1, keep)?;
            assert_eq!(y.shape(), i.shape());
            assert_eq!(i.to_vec::<i64>()?, [position, 1]);
            assert!(!i.requires_grad());
            y.sum_all()?.backward()?;
            let mut expected = [0.; 8];
            expected[position as usize] = 1.;
            expected[5] = 1.;
            assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, expected);
            x.zero_grad()?;
        }
    }
    Ok(())
}

#[test]
fn multi_axis_flat_positions_follow_requested_order() -> Result<()> {
    let x = Tensor::arange(0f64, 24., &CPU)?
        .reshape([2, 3, 4])?
        .require_grad()?;
    let (values, indices) = x.median_with_indices_dims(&[-1, 0], true)?;
    assert_eq!(values.dims(), [1, 3, 1]);
    assert_eq!(indices.to_vec::<i64>()?, [6; 3]);
    assert_eq!(values.detach().to_vec::<f64>()?, [3., 7., 11.]);
    let (values, indices) = x.median_with_indices_dims(&[0, 2], false)?;
    assert_eq!(indices.to_vec::<i64>()?, [3; 3]);
    assert_eq!(values.dims(), [3]);
    let med = x.median_dims(&[-1, 0], false)?;
    let q = x.quantile_dims(0.5, &[2, 0], false)?;
    let p = x.percentile_dims(50., &[0, 2], false)?;
    assert_eq!(q.detach().to_vec::<f64>()?, [7.5, 11.5, 15.5]);
    assert_eq!(q.detach().to_vec::<f64>()?, p.detach().to_vec::<f64>()?);
    med.add(&q)?.add(&p)?.sum_all()?.backward()?;
    let expected = [[0., 0., 0., 2.].repeat(3), [1., 0., 0., 0.].repeat(3)].concat();
    assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, expected);
    assert!(x.quantile_dims(0.5, &[2, -1], false).is_err());
    Ok(())
}

#[test]
fn quantile_weights_are_applied_before_float32_rounding() -> Result<()> {
    let x = Tensor::ones(4, DType::F32, &CPU)?;
    let (value, pull) = vjp(|t| t.quantile(0.5, 0, false), &x)?;
    assert_eq!(value.dtype(), DType::F64);
    let seed = Tensor::full(6e38f64, (), &CPU)?;
    let dx = pull.apply(&seed)?;
    assert_eq!(dx.to_vec::<f32>()?, [0., 3e38, 3e38, 0.]);
    let broadcast = Tensor::ones(1, DType::F32, &CPU)?.broadcast_as([4])?;
    let db = grad(|t| t.percentile(25., 0, false))(&broadcast)?;
    assert_eq!(db.to_vec::<f32>()?, [0.25, 0.75, 0., 0.]);
    let input = Tensor::from_slice(&[f64::NAN, 1., f64::NAN], 3, &CPU)?;
    let tiny = Tensor::full(f64::from_bits(1), (), &CPU)?;
    let (_, pb) = vjp(|t| t.quantile(0.25, 0, false), &input)?;
    assert_eq!(
        pb.apply(&tiny)?.to_vec::<f64>()?,
        [f64::from_bits(1), 0., 0.]
    );
    Ok(())
}

#[test]
fn double_transpose_interpolates_a_strided_direction_and_releases_input() -> Result<()> {
    let x = Tensor::arange(0f64, 24., &CPU)?
        .reshape([2, 4, 3])?
        .transpose(1, 2)?;
    let storage = x.weak_storage();
    let direction = x.affine(-1., 3.)?;
    let seed = Tensor::arange(1f64, 9., &CPU)?.reshape([4, 2])?.t()?;
    let f = |t: &Tensor| t.quantile(0.25, 1, false);
    let actual = grad(|g| vjp(f, &x)?.1.apply(g)?.mul(&direction)?.sum_all())(&seed)?;
    // Apply the original ranks to a decreasing direction; sorting it again is wrong.
    let expected = direction
        .get_on_dim(1, 0)?
        .add(&direction.get_on_dim(1, 1)?)?
        .div_scalar(2.)?;
    assert_eq!(actual.to_vec::<f64>()?, expected.to_vec::<f64>()?);
    let (_, pull) = vjp(f, &x)?;
    drop(x);
    assert!(storage.upgrade().is_none());
    assert_eq!(pull.apply(&seed)?.dims(), [2, 3, 4]);
    Ok(())
}
