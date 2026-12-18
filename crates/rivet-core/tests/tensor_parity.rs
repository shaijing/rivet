use rivet_core::{DType, Device, Error, Result, Tensor};

#[test]
fn tensor_parity_views_roll_and_padding() -> Result<()> {
    let x = Tensor::from_slice(&[3i32, 1, 1, 4, 2, 0], [2, 3], &Device::Cpu)?;
    let column = x.get_on_dim(1, 1)?;
    let windows = x.unfold(1, 2, 1)?;
    assert!(x.same_storage(&column) && x.same_storage(&windows));
    assert_eq!(column.to_vec::<i32>()?, [1, 2]);
    assert_eq!(windows.dims(), [2, 2, 2]);
    assert_eq!(windows.to_vec::<i32>()?, [3, 1, 1, 1, 4, 2, 2, 0]);
    assert_eq!(x.roll(-1, 1)?.to_vec::<i32>()?, [1, 1, 3, 2, 0, 4]);
    assert_eq!(
        Tensor::stack_padded(&[&column, &x.get(0)?], &[3], -1i32)?.to_vec::<i32>()?,
        [1, 2, -1, 3, 1, 1]
    );
    Ok(())
}

#[test]
fn argsort_orders_strided_rows_stably_and_keeps_nans_last() -> Result<()> {
    let x = Tensor::from_slice(
        &[
            99.0f32,
            99.0,
            f32::NAN,
            0.0,
            3.0,
            -0.0,
            1.0,
            f32::NAN,
            1.0,
            f32::NAN,
        ],
        [5, 2],
        &Device::Cpu,
    )?
    .narrow(0, 1, 4)?
    .transpose(0, 1)?;
    let ascending = x.argsort_last_dim(false)?;
    assert_eq!(ascending.dtype(), DType::I64);
    assert_eq!(ascending.dims(), [2, 4]);
    assert!(ascending.is_contiguous());
    assert_eq!(ascending.to_vec::<i64>()?, [2, 3, 1, 0, 0, 1, 2, 3]);
    assert_eq!(
        x.argsort_last_dim(true)?.to_vec::<i64>()?,
        [1, 2, 3, 0, 0, 1, 2, 3]
    );
    let repeated = x.narrow(1, 0, 1)?.broadcast_as([2, 3])?;
    assert_eq!(
        repeated.argsort_last_dim(true)?.to_vec::<i64>()?,
        [0, 1, 2, 0, 1, 2]
    );
    Ok(())
}

#[test]
fn argsort_handles_every_dtype_empty_axes_and_exact_large_integers() -> Result<()> {
    let cpu = &Device::Cpu;
    let input = Tensor::from_slice(&[3u8, 1, 1, 4, 2, 0], [2, 3], cpu)?;
    for dtype in [
        DType::U8,
        DType::U32,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::BF16,
        DType::F16,
        DType::F32,
        DType::F64,
    ] {
        assert_eq!(
            input
                .to_dtype(dtype)?
                .argsort_last_dim(false)?
                .to_vec::<i64>()?,
            [1, 2, 0, 2, 1, 0]
        );
    }
    let large = Tensor::from_slice(&[i64::MAX, i64::MAX - 1, i64::MIN], 3, cpu)?;
    assert_eq!(large.argsort_last_dim(false)?.to_vec::<i64>()?, [2, 1, 0]);
    for dims in [[2, 0], [0, 3], [usize::MAX, 0]] {
        let empty = Tensor::zeros(dims, DType::U8, cpu)?;
        assert_eq!(empty.argsort_last_dim(false)?.dims(), dims);
    }
    assert!(matches!(
        large.get(0)?.argsort_last_dim(false),
        Err(Error::InvalidDim { .. })
    ));
    Ok(())
}

#[test]
fn log_sum_exp_handles_infinities_and_nan() -> Result<()> {
    let x = Tensor::from_slice(
        &[
            f64::INFINITY,
            1.,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ],
        [3, 2],
        &Device::Cpu,
    )?;
    let reduced = x.log_sum_exp(&[1, 1])?.to_vec::<f64>()?;
    assert_eq!(reduced[0], f64::INFINITY);
    assert_eq!(reduced[1], f64::NEG_INFINITY);
    assert!(reduced[2].is_nan());
    assert!(x.log_sum_exp(&[])?.same_storage(&x));
    Ok(())
}

#[test]
fn leading_axis_copies_mix_offset_dense_and_strided_views() -> Result<()> {
    let source = Tensor::arange(0i32, 12, &Device::Cpu)?.reshape((3, 4))?;
    let row = source.get(1)?.narrow(0, 1, 3)?;
    let column = source.get_on_dim(1, 2)?;
    let empty = row.narrow(0, 3, 0)?;
    assert_eq!(row.force_contiguous()?.to_vec::<i32>()?, [5, 6, 7]);
    assert_eq!(
        Tensor::stack(&[&row, &column], 0)?.to_vec::<i32>()?,
        [5, 6, 7, 2, 6, 10]
    );
    assert_eq!(
        Tensor::cat(&[&empty, &column, &row], 0)?.to_vec::<i32>()?,
        [2, 6, 10, 5, 6, 7]
    );
    assert_eq!(
        Tensor::stack_padded(&[&row, &column], &[4], -1i32)?.to_vec::<i32>()?,
        [5, 6, 7, -1, 2, 6, 10, -1]
    );
    Ok(())
}
