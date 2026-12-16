use rivet_core::{
    DType, Device, ExclusiveOperand, ExclusiveTensor, Generator, OpId, OpParams, OpResult, Result,
    Tensor,
};

#[test]
fn random_calls_preserve_stream_across_rejected_and_empty_draws() -> Result<()> {
    let mut stream = Generator::new(417);
    let mut reference = stream.clone();
    let invalid = Tensor::from_slice(&[1f32, 2., 3., -1.], (2, 2), &Device::Cpu)?;
    // The first row succeeds. Failure on the second must roll back those draws.
    let sample = OpParams::Multinomial {
        samples: 2,
        replacement: true,
    };
    assert!(Tensor::apply_with_rng(OpId::Multinomial, &[&invalid], &sample, &mut stream).is_err());
    let empty = Tensor::zeros((0, 2), DType::F32, &Device::Cpu)?;
    Tensor::apply_with_rng(OpId::RandLike, &[&empty], &OpParams::None, &mut stream)?;
    assert!(
        Tensor::apply_with_rng(OpId::OnesLike, &[&invalid], &OpParams::None, &mut stream).is_err()
    );
    assert!(
        Tensor::apply_with_rng(OpId::RandLike, &[&invalid], &OpParams::Dim(0), &mut stream)
            .is_err()
    );
    assert_eq!(stream.state(), reference.state());

    for op in [OpId::RandnLike, OpId::RandLike] {
        let OpResult::Tensor(actual) =
            Tensor::apply_with_rng(op, &[&invalid], &OpParams::None, &mut stream)?
        else {
            panic!("expected tensor")
        };
        let expected = if op == OpId::RandLike {
            invalid.rand_like(&mut reference)?
        } else {
            invalid.randn_like(&mut reference)?
        };
        assert_eq!(actual.to_vec::<f32>()?, expected.to_vec::<f32>()?);
        assert_eq!(stream.state(), reference.state());
    }
    Ok(())
}

#[test]
fn failed_mutations_leave_both_exclusive_destinations_unchanged() -> Result<()> {
    use ExclusiveOperand::{Read, Write};
    let x = Tensor::from_slice(&[1f64, 2.], 2, &Device::Cpu)?;
    let y = Tensor::from_slice(&[3f64, 4.], 2, &Device::Cpu)?;
    let mut a = ExclusiveTensor::copy_from_tensor(&x)?;
    let mut b = ExclusiveTensor::copy_from_tensor(&y)?;
    assert!(
        a.apply(OpId::Rotate, Write(&mut b), &OpParams::None)
            .is_err()
    );
    assert!(matches!(
        a.apply(OpId::Swap, Read(&[&y.unsqueeze(0)?]), &OpParams::None),
        Err(rivet_core::Error::ShapeMismatchBinary { .. })
    ));
    assert!(matches!(
        a.apply(OpId::Swap, Read(&[&y]), &OpParams::None),
        Err(rivet_core::Error::InvalidArgument {
            reason: "incompatible operation parameters or operand access",
            ..
        })
    ));
    assert!(
        a.apply(OpId::Axpy, Write(&mut b), &OpParams::Alpha(9.))
            .is_err()
    );
    assert_eq!(a.into_tensor().to_vec::<f64>()?, [1., 2.]);
    assert_eq!(b.into_tensor().to_vec::<f64>()?, [3., 4.]);
    Ok(())
}

#[test]
fn pair_contracts_preserve_auxiliary_dtype_and_signed_axes() -> Result<()> {
    let x = Tensor::arange(0f32, 6., &Device::Cpu)?
        .reshape((2, 3))?
        .t()?;
    let OpResult::Pair(values, indices) = Tensor::apply(OpId::Cummax, &[&x], &OpParams::Dim(-1))?
    else {
        panic!("expected pair")
    };
    assert_eq!(values.to_vec::<f32>()?, [0., 3., 1., 4., 2., 5.]);
    assert_eq!(indices.to_vec::<i64>()?, [0, 1, 0, 1, 0, 1]);
    let params = OpParams::Stats {
        dims: vec![-1],
        keepdim: true,
        correction: 0,
    };
    let OpResult::Pair(var, mean) = Tensor::apply(OpId::VarMeanDims, &[&x], &params)? else {
        panic!("expected pair")
    };
    assert_eq!(var.dims(), &[3, 1]);
    assert_eq!(var.to_vec::<f32>()?, [2.25; 3]);
    assert_eq!(mean.to_vec::<f32>()?, [1.5, 2.5, 3.5]);
    assert!(x.var_mean_dims(&[-1, 1], true, 0).is_err());
    Ok(())
}

#[test]
fn views_alias_their_source_and_composites_may_allocate() -> Result<()> {
    let x = Tensor::arange(0i32, 3, &Device::Cpu)?;
    let y = Tensor::arange(1i32, 3, &Device::Cpu)?;
    let params = OpParams::GridIndexing(rivet_core::GridIndexing::XY);
    let OpResult::List(views) = Tensor::apply(OpId::Meshgrid, &[&x, &y], &params)? else {
        panic!("expected views")
    };
    assert!(views[0].same_storage(&x) && views[1].same_storage(&y));
    let OpResult::Iterator(mut iter) =
        Tensor::apply(OpId::IterDim, &[&views[0]], &OpParams::Dim(-1))?
    else {
        panic!("expected iterator")
    };
    assert_eq!(iter.len(), 3);
    assert!(iter.next().unwrap()?.same_storage(&x));
    let OpResult::Tensor(grid) = Tensor::apply(OpId::CartesianGrid, &[&x, &y], &params)? else {
        panic!("expected grid")
    };
    assert!(!grid.same_storage(&x) && !grid.same_storage(&y));
    assert_eq!(grid.dims(), &[2, 3, 2]);
    let OpResult::Tensor(sum) =
        Tensor::apply(OpId::BroadcastAdd, &[&x, &y.unsqueeze(1)?], &OpParams::None)?
    else {
        panic!("expected sum")
    };
    assert_eq!(sum.to_vec::<i32>()?, [1, 2, 3, 2, 3, 4]);
    Ok(())
}

#[test]
fn pointwise_scalar_kernels_preserve_strides_and_arithmetic_edges() -> Result<()> {
    let x = Tensor::from_slice(&[i16::MIN, -1, 0, i16::MAX], (2, 2), &Device::Cpu)?.t()?;
    assert_eq!(
        x.add_scalar(1i16)?.to_vec::<i16>()?,
        [i16::MIN + 1, 1, 0, i16::MIN]
    );
    assert_eq!(
        x.div_scalar(-1i16)?.to_vec::<i16>()?,
        [i16::MIN, 0, 1, -i16::MAX]
    );
    assert_eq!(x.lt_scalar(0i16)?.to_vec::<u8>()?, [1, 0, 1, 0]);
    assert!(matches!(
        x.div_scalar(0i16),
        Err(rivet_core::Error::DivisionByZero { dtype: DType::I16 })
    ));
    let y = Tensor::from_slice(&[f32::NAN, 0., -0.], 3, &Device::Cpu)?;
    let min = y.minimum_scalar(-0f32)?.to_vec::<f32>()?;
    let max = y.maximum_scalar(0f32)?.to_vec::<f32>()?;
    assert!(min.iter().all(|v| v.to_bits() == (-0f32).to_bits()));
    assert!(max.iter().all(|v| v.to_bits() == 0));
    Ok(())
}
