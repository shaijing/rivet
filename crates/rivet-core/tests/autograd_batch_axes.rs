#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Shape, Tensor,
    autograd::{TensorSpec, make_ir},
};

const CPU: Device = Device::Cpu;

fn spec(shape: impl Into<Shape>) -> Result<TensorSpec> {
    TensorSpec::new(shape, DType::F64, CPU)
}

fn sequence(shape: impl Into<Shape>) -> Result<Tensor> {
    let shape = shape.into();
    Tensor::arange(0f64, shape.elem_count() as f64, &CPU)?.reshape(shape)
}

#[test]
fn remove_then_reinsert_physical_batch_axes_without_sample_data() -> Result<()> {
    for n in [0, 1, 4] {
        let physical = [spec([2, n, 3])?, spec([3, n])?, spec(())?];
        let axes = [Some(1), Some(-1), None];
        let (size, lanes) = TensorSpec::vmap_lanes(&physical, &axes)?;
        assert_eq!(size, n);
        assert_eq!(lanes, [spec([2, 3])?, spec(3)?, spec(())?]);
        let program = make_ir(
            |t| Ok(vec![t[0].mul(&t[1])?.add(&t[2])?.sum(&[0], false)?]),
            &lanes,
        )?;
        let mapped = program.vmap(size, &axes, &[Some(-1)])?;
        assert_eq!(mapped.inputs(), physical);
        assert_eq!(mapped.output_specs(), [spec([3, n])?]);
        mapped.validate()?;
    }
    let input = [spec([2, 3])?, spec([2, 4])?];
    assert_eq!(
        TensorSpec::vmap_lanes(&input, &[Some(0)])?,
        (2, vec![spec(3)?, spec(4)?])
    );
    for axes in [&[None][..], &[Some(-1)], &[]] {
        assert!(matches!(
            TensorSpec::vmap_lanes(&input, axes),
            Err(Error::InvalidArgument { op: "vmap", .. })
        ));
    }
    assert!(matches!(
        TensorSpec::vmap_lanes(&input, &[Some(isize::MIN)]),
        Err(Error::InvalidAxis { rank: 2, .. })
    ));
    Ok(())
}

#[test]
fn nested_index_reads_and_additions_agree_with_independent_lanes() -> Result<()> {
    let ids = Tensor::from_slice(&[2i64, 2, 0], 3, &CPU)?;
    let dense = Tensor::from_slice(&[2i64, 2, 0, 1, 3, 1], [2, 3], &CPU)?;
    let base = sequence([2, 4])?;
    for select in [true, false] {
        let lane = make_ir(
            |xs| {
                let read = if select {
                    xs[0].index_select(&ids, 1)?
                } else {
                    xs[0].gather(&dense, 1)?
                };
                let add = if select {
                    xs[1].index_add(&ids, &read, 1)?
                } else {
                    xs[1].scatter_add(&dense, &read, 1)?
                };
                Ok(vec![read, add, xs[1].clone()])
            },
            &[spec([2, 4])?, spec([2, 4])?],
        )?;
        let mut count = None;
        for (outer, inner) in [(0, 3), (2, 0), (1, 1), (3, 5)] {
            let first = lane.vmap(inner, &[Some(-1), None], &[Some(1), Some(-1), None])?;
            let mapped = first.vmap(outer, &[Some(1), None], &[Some(-1), Some(1), None])?;
            let steps = mapped.instructions().len();
            assert_eq!(*count.get_or_insert(steps), steps);
            let x = sequence([2, outer, 4, inner])?;
            let values = mapped.run(&[x.clone(), base.clone()])?;
            assert_eq!(values[0].dims(), [2, inner, 3, outer]);
            assert_eq!(values[1].dims(), x.dims());
            assert!(values[2].same_storage(&base));
            for i in 0..outer {
                for j in 0..inner {
                    let source = x.get_on_dim(1, i)?.get_on_dim(2, j)?;
                    let expected = lane.run(&[source, base.clone()])?;
                    let read = values[0].get_on_dim(3, i)?.get_on_dim(1, j)?;
                    let added = values[1].get_on_dim(1, i)?.get_on_dim(2, j)?;
                    assert_eq!(read.to_vec::<f64>()?, expected[0].to_vec::<f64>()?);
                    assert_eq!(added.to_vec::<f64>()?, expected[1].to_vec::<f64>()?);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn mapped_prefix_gather_adjoint_restores_suffix_and_accumulates_shared_sources() -> Result<()> {
    let ids = Tensor::from_slice(&[1i64, 1, 0], [1, 3], &CPU)?;
    let lane = make_ir(
        |xs| Ok(vec![xs[0].gather(&ids, 1)?.add(&xs[1])?.sum_all()?]),
        &[spec([2, 4])?, spec(3)?],
    )?;
    let axes = [Some(1), None];
    for n in [0, 1, 5] {
        let args = [sequence([2, n, 4])?, sequence(3)?];
        let mapped = lane.vmap(n, &axes, &[Some(0)])?;
        let total = make_ir(
            |xs| Ok(vec![mapped.replay(xs)?[0].sum_all()?]),
            mapped.inputs(),
        )?;
        let gradient = total.grad()?.run(&args)?;
        let each = lane
            .grad()?
            .vmap(n, &axes, &[Some(1), Some(0)])?
            .run(&args)?;
        assert_eq!(gradient[0].dims(), [2, n, 4]);
        assert_eq!(gradient[0].to_vec::<f64>()?, each[0].to_vec::<f64>()?);
        assert_eq!(gradient[1].to_vec::<f64>()?, [n as f64; 3]);
        assert_eq!(
            gradient[1].to_vec::<f64>()?,
            each[1].sum(0)?.to_vec::<f64>()?
        );
        for i in 0..n {
            assert_eq!(
                gradient[0].get_on_dim(1, i)?.to_vec::<f64>()?,
                [1., 2., 0., 0., 0., 0., 0., 0.]
            );
        }
    }
    Ok(())
}
