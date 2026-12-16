use rivet_core::{
    DType, Device, Error, Result, Shape, Tensor,
    autograd::{TensorSpec, grad, make_ir},
};

const CPU: Device = Device::Cpu;

fn spec(shape: impl Into<Shape>) -> Result<TensorSpec> {
    TensorSpec::new(shape, DType::F64, CPU)
}

fn sequence(shape: impl Into<Shape>) -> Result<Tensor> {
    let shape = shape.into();
    Tensor::arange(1f64, 1. + shape.elem_count() as f64, &CPU)?.reshape(shape)
}

fn equal(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(actual.to_vec::<f64>()?, expected.to_vec::<f64>()?);
    Ok(())
}

#[test]
fn nonleading_inputs_broadcast_mapped_scalars_and_share_weights() -> Result<()> {
    let mut calls = 0;
    let lane = make_ir(
        |xs| {
            calls += 1;
            let y = xs[0].mul(&xs[1])?.add(&xs[2])?;
            Ok(vec![
                y.clone(),
                y.sum_all()?,
                xs[2].clone(),
                xs[2].clone(),
                xs[0].scalar(-2.)?,
            ])
        },
        &[spec(3)?, spec(())?, spec(3)?],
    )?;
    // Batch size equals the feature dimension: wrong alignment of the
    // mapped scalar would silently give the right shape and wrong values.
    let mapped = lane.vmap(
        3,
        &[Some(-1), Some(0), None],
        &[Some(1), Some(0), None, Some(-1), Some(0)],
    )?;
    let x = sequence([3, 3])?;
    let s = sequence(3)?;
    let w = sequence(3)?;
    let args = [x.clone(), s.clone(), w.clone()];
    let outputs = mapped.run(&args)?;
    let expected = x.broadcast_mul(&s)?.broadcast_add(&w.unsqueeze(1)?)?;
    equal(&outputs[0], &expected)?;
    equal(&outputs[1], &expected.sum(0)?)?;
    equal(&outputs[2], &w)?;
    equal(&outputs[3], &w.unsqueeze(1)?.broadcast_as([3, 3])?)?;
    equal(&outputs[4], &Tensor::full(-2f64, 3, &CPU)?)?;
    let dw = grad(|t| mapped.run(&[x.clone(), s.clone(), t.clone()])?[1].sum_all())(&w)?;
    equal(&dw, &Tensor::full(3f64, 3, &CPU)?)?;
    assert_eq!(calls, 1);
    Ok(())
}

#[test]
fn nested_maps_move_axes_around_lane_views_and_reductions() -> Result<()> {
    let lane = make_ir(
        |xs| {
            let grid = xs[0]
                .reshape([1, 2])?
                .broadcast_as([3, 2])?
                .permute(&[1, 0])?;
            Ok(vec![
                grid.mean(&[1], true)?.square()?,
                grid.sum(&[1, 0], false)?,
            ])
        },
        &[spec(2)?],
    )?;
    let inner = lane.vmap(3, &[Some(-1)], &[Some(1), Some(0)])?;
    let outer = inner.vmap(4, &[Some(1)], &[Some(-1), Some(-1)])?;
    let x = sequence([2, 4, 3])?;
    let values = outer.run(std::slice::from_ref(&x))?;
    equal(&values[0], &x.square()?.permute(&[0, 2, 1])?.unsqueeze(2)?)?;
    equal(&values[1], &x.sum(0)?.t()?.affine(3., 0.)?)?;
    let dx = grad(|t| outer.run(std::slice::from_ref(t))?[0].sum_all())(&x)?;
    equal(&dx, &x.affine(2., 0.)?)
}

#[test]
fn lifted_matmul_matches_independent_lane_products() -> Result<()> {
    for (lhs, rhs) in [
        (vec![3], vec![3]),
        (vec![3], vec![3, 2]),
        (vec![4, 3], vec![3]),
        (vec![4, 3], vec![3, 2]),
        (vec![2, 4, 3], vec![3]),
        (vec![3], vec![2, 3, 2]),
        (vec![2, 1, 4, 3], vec![5, 3, 2]),
    ] {
        let lane = make_ir(
            |xs| Ok(vec![xs[0].matmul(&xs[1])?]),
            &[spec(lhs.clone())?, spec(rhs.clone())?],
        )?;
        for axes in [[Some(0), Some(0)], [None, Some(0)], [Some(0), None]] {
            let input = |dims: &[usize], axis: Option<isize>| {
                let mut shape = dims.to_vec();
                if axis.is_some() {
                    shape.insert(0, 3);
                }
                sequence(shape)
            };
            let args = [input(&lhs, axes[0])?, input(&rhs, axes[1])?];
            let y = lane.vmap(3, &axes, &[Some(-1)])?.run(&args)?.remove(0);
            for i in 0..3 {
                let at = |j: usize| {
                    if axes[j].is_some() {
                        args[j].get(i)
                    } else {
                        Ok(args[j].clone())
                    }
                };
                equal(
                    &y.get_on_dim(y.rank() - 1, i)?,
                    &at(0)?.broadcast_matmul(&at(1)?)?,
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn empty_batches_shared_outputs_and_invalid_axis_contracts() -> Result<()> {
    let lane = make_ir(
        |xs| Ok(vec![xs[0].sum_all()?, xs[0].stop_gradient()?]),
        &[spec(2)?],
    )?;
    let empty = Tensor::zeros([0, 2], DType::F64, &CPU)?;
    let mapped = lane.vmap(0, &[Some(0)], &[Some(-1)])?;
    let values = mapped.run(std::slice::from_ref(&empty))?;
    assert_eq!(values[0].dims(), [0]);
    assert_eq!(values[1].dims(), [2, 0]);
    let result = lane
        .vmap(0, &[None], &[None, Some(0)])?
        .run(&[sequence(2)?])?;
    assert_eq!(result[0].to_scalar::<f64>()?, 3.);
    assert_eq!(result[1].dims(), [0, 2]);
    assert!(lane.vmap(1, &[Some(0)], &[Some(0), None]).is_err());
    assert!(lane.vmap(1, &[], &[Some(0)]).is_err());
    assert!(lane.vmap(1, &[Some(0)], &[]).is_err());
    assert!(matches!(
        lane.vmap(1, &[Some(isize::MIN)], &[Some(0)]),
        Err(Error::InvalidAxis { .. })
    ));
    assert!(matches!(
        lane.vmap(1, &[Some(0)], &[Some(1)]),
        Err(Error::InvalidAxis { .. })
    ));
    assert!(mapped.run(&[sequence([1, 2])?]).is_err());
    Ok(())
}

#[test]
fn per_example_gradients_share_one_program_across_lanes() -> Result<()> {
    let lane = make_ir(
        |xs| Ok(vec![xs[0].matmul(&xs[1])?.square()?]),
        &[spec(2)?, spec(2)?],
    )?;
    let derivative = lane.grad()?;
    let w = sequence(2)?;
    let mut count = None;
    for size in [1, 32, 1024] {
        let axes = [Some(0), None];
        let per_sample = derivative.vmap(size, &axes, &[Some(0)])?;
        assert_eq!(
            *count.get_or_insert(per_sample.instructions().len()),
            per_sample.instructions().len()
        );
        let x = sequence([size, 2])?;
        let args = [x.clone(), w.clone()];
        let per_sample_values = per_sample.run(&args)?;
        let twice = x.matmul(&w)?.affine(2., 0.)?.unsqueeze(1)?;
        equal(&per_sample_values[0], &twice.broadcast_mul(&w)?)?;
        equal(&per_sample_values[1], &twice.broadcast_mul(&x)?)?;

        let mapped = lane.vmap(size, &axes, &[Some(0)])?;
        let total = make_ir(
            |xs| Ok(vec![mapped.replay(xs)?[0].sum_all()?]),
            mapped.inputs(),
        )?;
        let gradients = total.grad()?.run(&args)?;
        equal(&gradients[0], &per_sample_values[0])?;
        equal(&gradients[1], &per_sample_values[1].sum(0)?)?;
    }
    Ok(())
}

#[test]
fn mapped_selector_aligns_shared_operands_before_extrema() -> Result<()> {
    let lane = make_ir(
        |xs| {
            let selected = xs[0].where_cond(&xs[1], &xs[2])?;
            Ok(vec![selected.min(&[0], false)?, selected.max(&[0], true)?])
        },
        &[spec(())?, spec(3)?, spec(3)?],
    )?;
    let mapped = lane.vmap(2, &[Some(0), Some(1), None], &[Some(0), Some(1)])?;
    let outputs = mapped.run(&[
        Tensor::from_slice(&[1., 0.], 2, &CPU)?,
        sequence([3, 2])?,
        Tensor::from_slice(&[9., 7., 8.], 3, &CPU)?,
    ])?;
    equal(&outputs[0], &Tensor::from_slice(&[1., 7.], 2, &CPU)?)?;
    equal(&outputs[1], &Tensor::from_slice(&[5., 9.], [1, 2], &CPU)?)
}
