use rivet_core::{DType, Device, Error, Result, Tensor};

#[test]
fn axes_cover_scalars_insertions_and_signed_duplicates() -> Result<()> {
    let t = Tensor::ones([2, 3, 4], DType::F32, &Device::Cpu)?;
    assert_eq!(t.normalize_axes(&[-1, 0, -2])?, [2, 0, 1]);
    assert_eq!(t.normalize_axis(-3)?, 0);
    assert_eq!(t.normalize_insert_axis(-4)?, 0);
    assert_eq!(t.normalize_insert_axis(3)?, 3);
    assert!(t.normalize_axes(&[])?.is_empty());
    assert!(matches!(
        t.normalize_axes(&[-1, 2]),
        Err(Error::DuplicateAxis { dim: 2 })
    ));
    for axis in [isize::MIN, -4, 3, isize::MAX] {
        assert!(matches!(
            t.normalize_axis(axis),
            Err(Error::InvalidAxis { .. })
        ));
    }
    let scalar = t.sum_all()?;
    assert!(scalar.normalize_axis(0).is_err());
    assert_eq!(scalar.normalize_insert_axis(-1)?, 0);
    assert_eq!(scalar.normalize_insert_axis(0)?, 0);
    Ok(())
}

#[test]
fn extrema_distinguish_strict_broadcast_and_scalar_calls() -> Result<()> {
    let x = Tensor::from_slice(&[0f32, -0., f32::NAN, 3.], (2, 2), &Device::Cpu)?;
    let row = Tensor::from_slice(&[-0f32, 0.], (1, 2), &Device::Cpu)?;
    assert!(matches!(
        x.minimum(&row),
        Err(Error::ShapeMismatchBinary { .. })
    ));
    let lo = x.broadcast_minimum(&row)?.to_vec::<f32>()?;
    let hi = x.broadcast_maximum(&row)?.to_vec::<f32>()?;
    assert!(lo[..3].iter().all(|v| v.to_bits() == (-0f32).to_bits()));
    assert_eq!(
        hi.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        [0, 0, (-0f32).to_bits(), 3f32.to_bits()]
    );
    assert_eq!(x.clamp(2f32, 1f32)?.to_vec::<f32>()?, [1.; 4]);
    assert!(x.maximum_scalar(f32::NAN)?.to_vec::<f32>()?[2].is_nan());
    assert_eq!(x.clamp_min(2f32)?.to_vec::<f32>()?, [2., 2., 2., 3.]);
    assert_eq!(x.clamp_max(1f32)?.to_vec::<f32>()?, [0., 0., 1., 1.]);
    Ok(())
}

#[test]
fn round_is_even_and_integer_scaling_is_exact() -> Result<()> {
    let f = Tensor::from_slice(&[-2.5f64, -1.5, -0.5, 0.5, 1.5, 2.5], 6, &Device::Cpu)?;
    let rounded = f.round()?.to_vec::<f64>()?;
    assert_eq!(rounded, [-2., -2., -0., 0., 2., 2.]);
    assert!(rounded[2].is_sign_negative());
    assert!(matches!(
        f.round_to(i32::MIN),
        Err(Error::InvalidDecimals { .. })
    ));
    let ints = Tensor::from_slice(
        &[9_007_199_254_740_995i64, -25, -15, 0, 15, 25],
        6,
        &Device::Cpu,
    )?;
    assert_eq!(
        ints.round_to(-1)?.to_vec::<i64>()?,
        [9_007_199_254_741_000, -20, -20, 0, 20, 20]
    );
    assert_eq!(ints.round_to(i32::MIN)?.to_vec::<i64>()?, [0; 6]);
    assert_eq!(ints.sign()?.to_vec::<i64>()?, [1, -1, -1, 0, 1, 1]);
    assert!(matches!(
        Tensor::full(255u8, (), &Device::Cpu)?.round_to(-1),
        Err(Error::RoundingOverflow { .. })
    ));
    assert_eq!(
        Tensor::full(255u8, (), &Device::Cpu)?
            .square()?
            .to_scalar::<u8>()?,
        1
    );
    Ok(())
}

#[test]
fn stable_math_respects_strides_and_domains() -> Result<()> {
    let tiny = Tensor::from_slice(&[1e-20f64, -1e-20], 2, &Device::Cpu)?
        .broadcast_as([3, 2])?
        .t()?;
    assert_eq!(
        tiny.log1p()?.expm1()?.to_vec::<f64>()?,
        tiny.to_vec::<f64>()?
    );
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let t = Tensor::from_slice(&[0f32, -1., 4., f32::INFINITY], (2, 2), &Device::Cpu)?
            .to_dtype(dtype)?
            .t()?;
        let y = t.rsqrt()?.to_dtype(DType::F64)?.to_vec::<f64>()?;
        assert_eq!(y[0], f64::INFINITY);
        assert_eq!(y[1], 0.5);
        assert!(y[2].is_nan());
        assert_eq!(y[3], 0.);
        assert_eq!(t.exp()?.dtype(), dtype);
        assert_eq!(t.narrow(0, 2, 0)?.log()?.elem_count(), 0);
    }
    let empty = Tensor::zeros([0, 3], DType::I64, &Device::Cpu)?;
    assert!(matches!(
        empty.sqrt(),
        Err(Error::UnsupportedDTypeForOp { op: "sqrt", .. })
    ));
    Ok(())
}
