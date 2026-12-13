use rivet_core::{DType, Device, Error, Result, Tensor};

#[test]
fn sorting_and_selection_follow_the_original_axis() -> Result<()> {
    let x = Tensor::from_slice(&[99i64, 99, 4, 1, 2, 3, 4, 1, 0, 5], [5, 2], &Device::Cpu)?
        .narrow(0, 1, 4)?;
    let (values, indices) = x.sort_with_indices(0, true)?;
    assert!(values.is_contiguous() && indices.is_contiguous());
    assert_eq!(indices.dtype(), DType::I64);
    assert_eq!(indices.to_vec::<i64>()?, [0, 3, 2, 1, 1, 0, 3, 2]);
    assert_eq!(values.to_vec::<i64>()?, [4, 5, 4, 3, 2, 1, 0, 1]);
    assert_eq!(
        x.gather(&indices, 0)?.to_vec::<i64>()?,
        values.to_vec::<i64>()?
    );
    assert_eq!(
        x.argsort(0, true)?.to_vec::<i64>()?,
        indices.to_vec::<i64>()?
    );
    let t = x.t()?;
    assert_eq!(
        t.argsort_last_dim(true)?.to_vec::<i64>()?,
        indices.t()?.to_vec::<i64>()?
    );
    assert_eq!(x.topk(2, 0, true, true)?.to_vec::<i64>()?, [4, 5, 4, 3]);
    assert_eq!(x.argtopk(2, 0, false, true)?.to_vec::<i64>()?, [3, 0, 1, 2]);
    let (v, i) = x.topk_with_indices(2, 0, true, false)?;
    assert_eq!(i.to_vec::<i64>()?, [0, 1, 2, 3]);
    assert_eq!(v.to_vec::<i64>()?, [4, 3, 4, 5]);
    assert_eq!(x.topk(0, 0, false, true)?.dims(), [0, 2]);
    assert!(matches!(
        x.argtopk(5, 0, true, true),
        Err(Error::InvalidTopK { .. })
    ));
    let wide = Tensor::from_slice(&[i64::MAX, i64::MAX - 1, i64::MIN], 3, &Device::Cpu)?;
    assert_eq!(
        wide.sort(0, false)?.to_vec::<i64>()?,
        [i64::MIN, i64::MAX - 1, i64::MAX]
    );
    assert_eq!(wide.median(0, false)?.to_scalar::<i64>()?, i64::MAX - 1);
    Ok(())
}

#[test]
fn extrema_return_first_ties_and_nan_positions() -> Result<()> {
    let nan = f64::NAN;
    let x = Tensor::from_slice(
        &[1., nan, 2., nan, -0., 0., 0., -0., 4., 4., 3., 2.],
        [3, 4],
        &Device::Cpu,
    )?;
    for dim in 0..2 {
        for (min, (values, ids)) in [
            (true, x.min_with_indices(dim, true)?),
            (false, x.max_with_indices(dim, true)?),
        ] {
            let expected = if min {
                x.min_keepdim(dim)?
            } else {
                x.max_keepdim(dim)?
            };
            let positions = if min {
                x.argmin_keepdim(dim)?
            } else {
                x.argmax_keepdim(dim)?
            };
            assert!(values.all_close(&expected, 0., 0., true)?);
            assert_eq!(ids.to_vec::<i64>()?, positions.to_vec::<i64>()?);
            assert!(values.all_close(&x.gather(&ids, dim)?, 0., 0., true)?);
        }
    }
    let (v, i) = x.topk_with_indices(3, 1, true, true)?;
    assert_eq!(i.get(0)?.to_vec::<i64>()?, [2, 0, 1]);
    assert!(v.get(0)?.read_scalar_at::<f64>(2)?.is_nan());
    assert_eq!(i.get(1)?.to_vec::<i64>()?, [0, 1, 2]);
    Ok(())
}

#[test]
fn quantiles_interpolate_while_medians_retain_indices() -> Result<()> {
    let x = Tensor::from_slice(&[3i32, 1, 1, 2, 7], 5, &Device::Cpu)?.unfold(0, 4, 1)?;
    let (med, ids) = x.median_with_indices(1, true)?;
    assert_eq!(med.dims(), [2, 1]);
    assert_eq!(med.to_vec::<i32>()?, [1, 1]);
    assert_eq!(ids.to_vec::<i64>()?, [2, 1]);
    assert_eq!(x.quantile(0.5, 1, false)?.to_vec::<f64>()?, [1.5, 1.5]);
    assert_eq!(x.percentile(75., 1, false)?.to_vec::<f64>()?, [2.25, 3.25]);
    for q in [-1., 1.1, f64::INFINITY, f64::NAN] {
        assert!(matches!(
            x.quantile(q, 1, false),
            Err(Error::InvalidQuantile { .. })
        ));
    }
    assert!(x.percentile(101., 1, false).is_err());
    let extremes = Tensor::from_slice(&[-f64::MAX, f64::MAX], 2, &Device::Cpu)?;
    assert_eq!(extremes.quantile(0.5, 0, false)?.to_scalar::<f64>()?, 0.);
    Ok(())
}

#[test]
fn nan_reductions_handle_empty_and_missing_groups() -> Result<()> {
    let n = f32::NAN;
    let x = Tensor::from_slice(&[n, 1., -4., n, n, n], [2, 3], &Device::Cpu)?;
    assert_eq!(x.nan_sum(1, false)?.to_vec::<f32>()?, [-3., 0.]);
    for (result, expected) in [
        (x.nan_min(1, false)?, -4.),
        (x.nan_max(1, false)?, 1.),
        (x.nan_mean(1, false)?, -1.5),
    ] {
        let data = result.to_vec::<f32>()?;
        assert_eq!(data[0], expected);
        assert!(data[1].is_nan());
    }
    let empty = x.narrow(1, 3, 0)?;
    assert_eq!(empty.nan_sum(1, false)?.to_vec::<f32>()?, [0., 0.]);
    assert!(empty.nan_mean(1, true)?.is_nan()?.all()?.to_bool()?);
    assert!(matches!(
        empty.nan_min(1, false),
        Err(Error::EmptyReduction { .. })
    ));
    assert!(empty.max_with_indices(1, false).is_err());
    assert!(empty.median(1, false).is_err());
    assert!(empty.quantile(0.5, 1, false).is_err());
    assert_eq!(empty.sort_with_indices(1, false)?.0.dims(), [2, 0]);
    assert_eq!(empty.topk(1, 0, true, true)?.dims(), [1, 0]);
    let huge = Tensor::full(3u8, (), &Device::Cpu)?.broadcast_as([usize::MAX])?;
    assert_eq!(huge.argtopk(3, 0, true, true)?.to_vec::<i64>()?, [0, 1, 2]);
    assert_eq!(huge.median(0, false)?.to_scalar::<u8>()?, 3);
    Ok(())
}

#[test]
fn small_prefix_selection_agrees_with_full_stable_sort() -> Result<()> {
    let data: Vec<f32> = (0..513)
        .map(|i| {
            if i % 9 == 0 {
                f32::NAN
            } else {
                (i * 13 % 17) as f32
            }
        })
        .collect();
    let x = Tensor::from_vec(data, (3, 171), &Device::Cpu)?.t()?;
    for largest in [false, true] {
        let (values, ids) = x.sort_with_indices(0, largest)?;
        for k in [1, 2, 3, 4, 5, 8, 21, 22, 157, 171] {
            let (v, i) = x.topk_with_indices(k, 0, largest, true)?;
            assert_eq!(i.to_vec::<i64>()?, ids.narrow(0, 0, k)?.to_vec::<i64>()?);
            assert!(v.all_close(&values.narrow(0, 0, k)?, 0., 0., true)?);
            let selected = x.argtopk(k, 0, largest, false)?;
            assert_eq!(
                selected.to_vec::<i64>()?,
                i.sort(0, false)?.to_vec::<i64>()?
            );
        }
    }
    Ok(())
}
