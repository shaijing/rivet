use rivet_core::{DType, Device, ExclusiveTensor, Generator, GridIndexing, Result, Tensor};

#[test]
fn random_calls_preserve_stream_across_rejected_and_empty_draws() -> Result<()> {
    let mut stream = Generator::new(417);
    let mut reference = stream.clone();
    let invalid = Tensor::from_slice(&[1f32, 2., 3., -1.], (2, 2), &Device::Cpu)?;
    // The first row succeeds. Failure on the second must roll back those draws.
    assert!(invalid.multinomial(2, true, &mut stream).is_err());
    let empty = Tensor::zeros((0, 2), DType::F32, &Device::Cpu)?;
    empty.rand_like(&mut stream)?;
    assert_eq!(stream.state(), reference.state());
    assert_eq!(
        invalid.rand_like(&mut stream)?.to_vec::<f32>()?,
        invalid.rand_like(&mut reference)?.to_vec::<f32>()?
    );
    Ok(())
}

#[test]
fn failed_mutations_leave_both_exclusive_destinations_unchanged() -> Result<()> {
    let x = Tensor::ones(2, DType::F32, &Device::Cpu)?;
    let y = Tensor::zeros((1, 2), DType::F32, &Device::Cpu)?;
    let mut a = ExclusiveTensor::copy_from_tensor(&x)?;
    let mut b = ExclusiveTensor::copy_from_tensor(&y)?;
    assert!(a.swap(&mut b).is_err());
    assert!(a.rotate(&mut b, 0., 1.).is_err());
    assert!(a.axpy(2., &y).is_err());
    assert_eq!(
        a.into_tensor().expect("restore tensor").to_vec::<f32>()?,
        [1., 1.]
    );
    assert_eq!(
        b.into_tensor().expect("restore tensor").to_vec::<f32>()?,
        [0., 0.]
    );
    Ok(())
}

#[test]
fn pair_contracts_preserve_auxiliary_dtype_and_signed_axes() -> Result<()> {
    let x = Tensor::arange(0f32, 6., &Device::Cpu)?
        .reshape((2, 3))?
        .t()?;
    let (values, indices) = x.cummax(1)?;
    assert_eq!(values.to_vec::<f32>()?, [0., 3., 1., 4., 2., 5.]);
    assert_eq!(indices.to_vec::<i64>()?, [0, 1, 0, 1, 0, 1]);
    let (var, mean) = x.var_mean_dims(&[-1], true, 0)?;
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
    let views = Tensor::meshgrid(&[&x, &y], GridIndexing::XY)?;
    assert!(views[0].same_storage(&x) && views[1].same_storage(&y));
    let mut iter = views[0].iter_dim(1)?;
    assert_eq!(iter.len(), 3);
    assert!(iter.next().unwrap()?.same_storage(&x));
    let grid = Tensor::cartesian_grid(&[&x, &y], GridIndexing::XY)?;
    assert!(!grid.same_storage(&x) && !grid.same_storage(&y));
    assert_eq!(grid.dims(), &[2, 3, 2]);
    let sum = x.broadcast_add(&y.unsqueeze(1)?)?;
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
