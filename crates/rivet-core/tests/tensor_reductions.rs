use rivet_core::{DType, Device, Error, Result, Tensor};

#[test]
fn signed_axes_and_empty_selection_are_distinct_from_full_reduction() -> Result<()> {
    let x = Tensor::arange(0i32, 24, &Device::Cpu)?
        .reshape([2, 3, 4])?
        .permute(&[1, 0, 2])?;
    assert_eq!(x.sum_dims(&[-1, 0], true)?.dims(), &[1, 2, 1]);
    assert_eq!(x.sum_dims(&[0, 2], false)?.to_vec::<i32>()?, [66, 210]);
    assert_eq!(x.mean_dims(&[0, -1], false)?.to_vec::<i32>()?, [5, 17]);
    assert_eq!(x.min_dims(&[0, -1], false)?.to_vec::<i32>()?, [0, 12]);
    assert_eq!(x.max_dims(&[-1, 0], false)?.to_vec::<i32>()?, [11, 23]);
    assert_eq!(x.max_dims(&[-1, 1, 0], true)?.dims(), &[1, 1, 1]);
    assert!(x.mean_dims(&[], true)?.same_storage(&x));
    assert!(x.sum_dims(&[], false)?.same_storage(&x));
    assert!(matches!(
        x.prod_dims(&[2, -1], false),
        Err(Error::DuplicateAxis { .. })
    ));
    assert!(matches!(
        x.min_dims(&[-4], false),
        Err(Error::InvalidAxis { .. })
    ));
    let y = x.to_dtype(DType::F64)?;
    let kept = y.log_sum_exp_dims(&[0, -1, 2], true)?;
    assert_eq!(kept.dims(), &[1, 2, 1]);
    assert_eq!(
        kept.to_vec::<f64>()?,
        y.log_sum_exp(&[0, 2])?.to_vec::<f64>()?
    );
    Ok(())
}

#[test]
fn means_truncate_once_and_joint_statistics_preserve_small_deviations() -> Result<()> {
    let ints = Tensor::from_slice(&[0i32, 1, 1, 2], (2, 2), &Device::Cpu)?;
    assert_eq!(ints.mean_dims(&[0, 1], false)?.to_scalar::<i32>()?, 1);
    let n = i64::MAX - 2;
    let wide = Tensor::from_slice(&[n, n + 1, n + 2], 3, &Device::Cpu)?;
    assert_eq!(wide.mean_all()?.to_scalar::<i64>()?, n + 1);
    assert_eq!(wide.mean_keepdim(0)?.to_vec::<i64>()?, [n + 1]);
    assert_eq!(wide.var(0)?.to_scalar::<i64>()?, 1);
    let (std, mean) = wide.std_mean(0)?;
    assert_eq!(mean.to_scalar::<i64>()?, n + 1);
    assert_eq!(std.to_scalar::<i64>()?, 1);

    let offset = 1e15;
    let x = Tensor::from_slice(&[offset - 1., offset, offset + 1.], 3, &Device::Cpu)?;
    let (var, mean) = x.var_mean(0)?;
    assert_eq!(var.to_scalar::<f64>()?, 1.);
    assert_eq!(mean.to_scalar::<f64>()?, offset);
    assert_eq!(x.std_keepdim(0)?.to_vec::<f64>()?, [1.]);
    assert_eq!(x.var_with_correction(0, 0)?.to_scalar::<f64>()?, 2. / 3.);
    assert_eq!(
        x.std_with_correction(0, 0)?.to_scalar::<f64>()?,
        (2f64 / 3.).sqrt()
    );
    assert!(matches!(
        x.std_dims(&[0], false, 3),
        Err(Error::InvalidReduction { .. })
    ));
    assert!(matches!(
        x.var_dims(&[0], false, usize::MAX),
        Err(Error::InvalidReduction { .. })
    ));
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        let x = Tensor::from_slice(&[100., 101., 102.], 3, &Device::Cpu)?.to_dtype(dtype)?;
        let (v, m) = x.var_mean(0)?;
        assert_eq!(v.dtype(), dtype);
        assert_eq!(v.to_dtype(DType::F64)?.to_scalar::<f64>()?, 1.);
        assert_eq!(m.to_dtype(DType::F64)?.to_scalar::<f64>()?, 101.);
    }
    Ok(())
}

#[test]
fn scans_wrap_integers_and_preserve_first_ties_and_nan_positions() -> Result<()> {
    let x = Tensor::from_slice(&[200u8, 2, 3, 4, 5, 6], [2, 3], &Device::Cpu)?;
    assert_eq!(x.prod(1)?.to_vec::<u8>()?, [176, 120]);
    assert_eq!(x.prod_keepdim(1)?.dims(), &[2, 1]);
    assert_eq!(x.prod_all()?.to_scalar::<u8>()?, 128);
    assert_eq!(
        x.t()?.cumprod(0)?.to_vec::<u8>()?,
        [200, 4, 144, 20, 176, 120]
    );
    let floats = Tensor::from_slice(&[3f32, 3., 1., 1., f32::NAN, -8.], 6, &Device::Cpu)?;
    let (mins, mi) = floats.cummin(0)?;
    let (maxs, ma) = floats.cummax(0)?;
    assert_eq!(mi.to_vec::<i64>()?, [0, 0, 2, 2, 4, 4]);
    assert_eq!(ma.to_vec::<i64>()?, [0, 0, 0, 0, 4, 4]);
    assert!(mins.read_scalar_at::<f32>(5)?.is_nan());
    assert!(maxs.read_scalar_at::<f32>(5)?.is_nan());
    Ok(())
}

#[test]
fn empty_groups_and_empty_outputs_have_distinct_contracts() -> Result<()> {
    let x = Tensor::zeros([2, 0, 3], DType::F32, &Device::Cpu)?;
    assert_eq!(x.prod_dims(&[0, 1], false)?.to_vec::<f32>()?, [1.; 3]);
    assert_eq!(x.prod_all()?.to_scalar::<f32>()?, 1.);
    assert!(matches!(x.std(1), Err(Error::EmptyReduction { .. })));
    assert_eq!(x.std(0)?.dims(), &[0, 3]);
    let (values, indices) = x.cummax(1)?;
    assert_eq!(values.dims(), x.dims());
    assert_eq!(indices.dtype(), DType::I64);
    let wide = Tensor::zeros([usize::MAX, 2, 0], DType::U8, &Device::Cpu)?;
    assert_eq!(wide.prod_dims(&[0, 1], false)?.dims(), &[0]);
    assert_eq!(wide.mean_dims(&[0, 1], false)?.dims(), &[0]);
    Ok(())
}
