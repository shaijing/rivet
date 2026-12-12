#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{IndexAction, Primitive, TensorSpec, linearize_many, make_ir},
};

#[test]
fn prefix_gather_restores_full_shape_and_accumulates_duplicates() -> Result<()> {
    let ids = Tensor::from_slice(&[2i32, 0, 2, 1, 0, 1], (3, 2), &Device::Cpu)?.transpose(0, 1)?;
    let inputs = [Tensor::from_slice(
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
        (3, 4),
        &Device::Cpu,
    )?];
    let seed = Tensor::from_slice(&[2., 3., 5., 7., 11., 13.], (2, 3), &Device::Cpu)?;
    let p = make_ir(
        |x| Ok(vec![x[0].gather(&ids, 1)?]),
        &[TensorSpec::of(&inputs[0])],
    )?;
    let (_, staged) = p.linearize()?.run(&inputs)?;
    let (_, eager) = linearize_many(|x| Ok(vec![x[0].gather(&ids, 1)?]), &inputs)?;
    for map in [p.verify_linear()?, staged, eager.verified()?] {
        assert!(map.residuals().is_empty());
        let reverse = map.transpose()?;
        let result = reverse.apply(std::slice::from_ref(&seed))?;
        assert_eq!(result[0].dims(), [3, 4]);
        assert_eq!(
            result[0].to_vec::<f64>()?,
            [5., 0., 5., 0., 7., 24., 0., 0., 0., 0., 0., 0.]
        );
        for forward in [map, reverse.transpose()?] {
            assert_eq!(
                forward.apply(&inputs)?[0].to_vec::<f64>()?,
                [3., 3., 1., 5., 6., 6.]
            );
        }
    }
    Ok(())
}

#[test]
fn additive_maps_read_every_source_even_at_a_collision() -> Result<()> {
    let ids = Tensor::from_slice(&[1i64, 1, 0], 3, &Device::Cpu)?;
    let dense = ids.broadcast_as((2, 3))?;
    let inputs = [
        Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?,
        Tensor::from_slice(&[5f32, 6., 7., 8., 9., 10.], (2, 3), &Device::Cpu)?,
    ];
    for select in [true, false] {
        let index = IndexAction::new(
            inputs[0].shape(),
            if select { &ids } else { &dense },
            1,
            select,
        )?;
        let op = Primitive::IndexedAdd(index.transpose());
        let p = make_ir(
            |x| Ok(vec![x[0].bind(op.clone(), &[&x[0], &x[1]])?]),
            &inputs.each_ref().map(TensorSpec::of),
        )?;
        let (_, staged) = p.linearize()?.run(&inputs)?;
        let (_, eager) = linearize_many(|x| Ok(vec![op.execute(&[&x[0], &x[1]])?]), &inputs)?;
        for map in [p.verify_linear()?, staged, eager.verified()?] {
            assert_eq!(map.apply(&inputs)?[0].to_vec::<f32>()?, [8., 13., 13., 21.]);
            let result = map.transpose()?.apply(&inputs[..1])?;
            assert_eq!(result[0].to_vec::<f32>()?, [1., 2., 3., 4.]);
            assert_eq!(result[1].to_vec::<f32>()?, [2., 2., 1., 4., 4., 3.]);
        }
    }
    Ok(())
}

#[test]
fn empty_index_and_invalid_metadata() -> Result<()> {
    let spec = TensorSpec::new((2, 3), DType::F64, Device::Cpu)?;
    let ids = Tensor::zeros(0, DType::I64, &Device::Cpu)?;
    let map = make_ir(
        |x| Ok(vec![x[0].index_select(&ids, 1)?]),
        std::slice::from_ref(&spec),
    )?
    .verify_linear()?;
    let zero = map
        .transpose()?
        .apply(&[Tensor::zeros((2, 0), DType::F64, &Device::Cpu)?])?;
    assert_eq!(zero[0].to_vec::<f64>()?, [0.; 6]);
    let read = IndexAction::new(&spec.shape, &ids, 1, true)?;
    assert!(
        Primitive::IndexedAdd(read.clone())
            .infer(&[&spec, &spec])
            .is_err()
    );
    assert!(matches!(
        Primitive::Index(read.transpose()).infer(&[&spec]),
        Err(Error::ShapeMismatchBinary { .. })
    ));
    for bad in [-1i64, 3] {
        let ids = Tensor::from_slice(&[bad], 1, &Device::Cpu)?;
        assert!(IndexAction::new(&spec.shape, &ids, 1, true).is_err());
    }
    assert!(matches!(
        IndexAction::new(&spec.shape, &ids, 2, true),
        Err(Error::InvalidDim { .. })
    ));
    assert!(matches!(
        IndexAction::new(&spec.shape, &ids, 0, false),
        Err(Error::InvalidRank { .. })
    ));
    Ok(())
}

#[test]
fn native_read_scatter_and_transpose_preserve_collision_order() -> Result<()> {
    let ids = Tensor::from_slice(&[2i32, 0, 2, 1, 0, 1], (3, 2), &Device::Cpu)?.transpose(0, 1)?;
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_slice(
            &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
            (3, 4),
            &Device::Cpu,
        )?
        .to_dtype(dtype)?;
        let seed = Tensor::from_slice(&[2., 3., 5., 7., 11., 13.], (2, 3), &Device::Cpu)?
            .to_dtype(dtype)?;
        let p = make_ir(|v| Ok(vec![v[0].gather(&ids, 1)?]), &[TensorSpec::of(&x)])?;
        let xs = std::slice::from_ref(&x);
        assert_eq!(
            p.compile()?.run(xs)?[0]
                .to_dtype(DType::F64)?
                .to_vec::<f64>()?,
            [3., 3., 1., 5., 6., 6.]
        );
        let dx = p.vjp()?.compile()?.run(&[x, seed])?;
        assert_eq!(
            dx[0].to_dtype(DType::F64)?.to_vec::<f64>()?,
            [5., 0., 5., 0., 7., 24., 0., 0., 0., 0., 0., 0.]
        );
    }
    Ok(())
}
