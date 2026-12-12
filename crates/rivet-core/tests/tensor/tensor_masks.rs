use rivet_core::{DType, Device, Error, Result, Tensor};

const CPU: Device = Device::Cpu;

#[test]
fn classification_and_replacements_respect_strides_and_float_ranges() -> Result<()> {
    for (dtype, max) in [
        (DType::F32, f32::MAX as f64),
        (DType::F64, f64::MAX),
        (DType::F16, 65504.),
        (DType::BF16, half::bf16::MAX.to_f64()),
    ] {
        let x = Tensor::from_slice(
            &[f64::NAN, 1., f64::NEG_INFINITY, -0., f64::INFINITY, 5.],
            (2, 3),
            &CPU,
        )?
        .to_dtype(dtype)?
        .t()?;
        assert!(x.contains_nan()?);
        assert!(!x.narrow(0, 1, 2)?.contains_nan()?);
        assert_eq!(x.is_nan()?.to_vec::<u8>()?, [1, 0, 0, 0, 0, 0]);
        assert_eq!(x.is_inf()?.to_vec::<u8>()?, [0, 0, 0, 1, 1, 0]);
        assert_eq!(x.is_finite()?.to_vec::<u8>()?, [0, 1, 1, 0, 0, 1]);
        let clean = x
            .nan_to_num(-2., None, None)?
            .to_dtype(DType::F64)?
            .to_vec::<f64>()?;
        assert_eq!(clean, [-2., -0., 1., max, -max, 5.]);
        assert!(clean[1].is_sign_negative());
        assert_eq!(
            x.nan_to_num(0., Some(3.), Some(-4.))?
                .to_dtype(DType::F64)?
                .to_vec::<f64>()?,
            [0., -0., 1., 3., -4., 5.]
        );
    }
    let x = Tensor::full(i64::MAX, [2], &CPU)?;
    assert!(x.nan_to_num(1., None, None)?.same_storage(&x));
    assert_eq!(x.is_finite()?.to_vec::<u8>()?, [1, 1]);
    assert!(!x.contains_nan()?);
    Ok(())
}

#[test]
fn truth_reductions_normalize_nonzero_bytes_and_empty_identities() -> Result<()> {
    let row = Tensor::from_slice(&[0u8, 3, 255], (1, 3), &CPU)?;
    let column = Tensor::from_slice(&[7u8, 0], (2, 1), &CPU)?;
    assert_eq!(
        row.logical_and(&column)?.to_vec::<u8>()?,
        [0, 1, 1, 0, 0, 0]
    );
    assert_eq!(
        row.logical_xor(&column)?.to_vec::<u8>()?,
        [1, 0, 0, 0, 1, 1]
    );
    let or = row.logical_or(&column)?;
    assert_eq!(or.logical_not()?.to_vec::<u8>()?, [0, 0, 0, 1, 0, 0]);
    assert_eq!(or.all_dim(1, true)?.dims(), [2, 1]);
    assert_eq!(or.t()?.all_dim(0, false)?.to_vec::<u8>()?, [1, 0]);
    assert_eq!(or.any_dim(0, false)?.to_vec::<u8>()?, [1, 1, 1]);
    let empty = Tensor::zeros([2, 0], DType::U8, &CPU)?;
    assert_eq!(empty.any()?.to_scalar::<u8>()?, 0);
    assert_eq!(empty.all()?.to_scalar::<u8>()?, 1);
    assert_eq!(empty.all_dim(1, false)?.to_vec::<u8>()?, [1, 1]);
    assert_eq!(empty.any_dim(0, false)?.dims(), [0]);
    assert!(row.to_dtype(DType::I64)?.any().is_err());
    Ok(())
}

#[test]
fn selection_and_nonzero_follow_logical_order() -> Result<()> {
    let x = Tensor::from_slice(&[0i64, 4, i64::MAX, 7, 0, 0], (2, 3), &CPU)?.t()?;
    let mask = Tensor::from_slice(&[1u8, 2, 0], (3, 1), &CPU)?;
    assert_eq!(x.mask_select(&mask)?.to_vec::<i64>()?, [0, 7, 4, 0]);
    let hits = x.argwhere()?;
    assert_eq!(hits.dims(), [3, 2]);
    assert_eq!(hits.to_vec::<i64>()?, [0, 1, 1, 0, 2, 0]);
    let axes = x.nonzero()?;
    assert_eq!(axes[0].to_vec::<i64>()?, [0, 1, 2]);
    assert_eq!(axes[1].to_vec::<i64>()?, [1, 0, 0]);
    let scalar = Tensor::full(1u8, (), &CPU)?;
    assert_eq!(scalar.argwhere()?.dims(), [1, 0]);
    assert_eq!(scalar.logical_not()?.argwhere()?.dims(), [0, 0]);
    assert!(scalar.nonzero()?.is_empty());
    let zeros = Tensor::zeros((0, 2), DType::F32, &CPU)?;
    assert_eq!(zeros.argwhere()?.dims(), [0, 2]);
    assert_eq!(zeros.mask_select(&scalar)?.dims(), [0]);
    assert_eq!(scalar.mask_select(&mask)?.to_vec::<u8>()?, [1, 1]);
    assert!(scalar.broadcast_as([usize::MAX])?.logical_not().is_err());
    Ok(())
}

#[test]
fn one_hot_preserves_integer_values_axis_and_ignore_index() -> Result<()> {
    let ids = Tensor::from_slice(&[2i64, 1, -1, 2], (2, 2), &CPU)?.t()?;
    let output = ids.one_hot_fill(3, 1, i64::MAX, -1i64, Some(-1))?;
    assert_eq!(output.dims(), [2, 3, 2]);
    assert_eq!(
        output.to_vec::<i64>()?,
        [
            -1,
            -1,
            -1,
            -1,
            i64::MAX,
            -1,
            -1,
            -1,
            i64::MAX,
            -1,
            -1,
            i64::MAX
        ]
    );
    assert_eq!(
        ids.one_hot_as(3, -3, DType::U8, Some(-1))?.dims(),
        [3, 2, 2]
    );
    assert_eq!(
        Tensor::full(0i32, (), &CPU)?.one_hot(2)?.to_vec::<f32>()?,
        [1., 0.]
    );
    assert_eq!(ids.narrow(0, 0, 0)?.one_hot(3)?.dims(), [0, 2, 3]);
    assert!(matches!(
        ids.one_hot(3),
        Err(Error::InvalidClassIndex { label: -1, .. })
    ));
    assert!(matches!(
        ids.one_hot(2),
        Err(Error::InvalidClassIndex { label: 2, .. })
    ));
    assert!(matches!(
        ids.one_hot(0),
        Err(Error::InvalidClassCount { .. })
    ));
    assert!(matches!(
        ids.one_hot(usize::MAX),
        Err(Error::ShapeElementCountOverflow)
    ));
    assert!(ids.to_dtype(DType::F32)?.one_hot(3).is_err());
    Ok(())
}

#[test]
fn close_checks_precision_special_values_and_broadcasts() -> Result<()> {
    let x = Tensor::from_slice(&[i64::MAX, i64::MIN], (2, 1), &CPU)?;
    let y = Tensor::from_slice(&[i64::MAX - 1, i64::MAX], (1, 2), &CPU)?;
    assert_eq!(x.is_close(&y, 0., 0., false)?.to_vec::<u8>()?, [0, 1, 0, 0]);
    assert!(!x.all_close(&y, 0., 1., false)?);
    let a = Tensor::from_slice(&[f64::NAN, f64::INFINITY, -0., f64::MAX], 4, &CPU)?;
    let b = Tensor::from_slice(&[f64::NAN, f64::INFINITY, 0., -f64::MAX], 4, &CPU)?;
    assert_eq!(
        a.is_close(&b, 1.5, 0., false)?.to_vec::<u8>()?,
        [0, 1, 1, 0]
    );
    assert!(a.all_close(&b, 2., 0., true)?);
    let empty = a.narrow(0, 4, 0)?;
    assert!(empty.all_close(&empty, 0., 0., true)?);
    for tol in [-1., f64::INFINITY, f64::NAN] {
        assert!(matches!(
            a.all_close(&a, tol, 0., false),
            Err(Error::InvalidTolerance)
        ));
        assert!(matches!(
            a.is_close(&a, 0., tol, false),
            Err(Error::InvalidTolerance)
        ));
    }
    Ok(())
}
