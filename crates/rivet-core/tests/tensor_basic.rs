use rivet_core::{DType, Device, Error, Result, Tensor};

#[test]
fn ranges_keep_the_integer_domain_and_reject_invalid_progress() -> Result<()> {
    let cpu = &Device::Cpu;
    let n = (1i64 << 53) + 1;
    let x = Tensor::arange_step(n + 4, n - 1, -2, cpu)?;
    assert_eq!(x.to_vec::<i64>()?, [n + 4, n + 2, n]);
    assert_eq!(Tensor::arange_step(3i32, 0, 2, cpu)?.elem_count(), 0);
    assert!(matches!(
        Tensor::arange_step(0u8, 5, 0, cpu),
        Err(Error::InvalidRangeStep)
    ));
    assert!(matches!(
        Tensor::arange_step(254u8, 255, 2, cpu),
        Err(Error::RangeOverflow)
    ));
    assert!(Tensor::arange(i64::MIN, i64::MAX, cpu).is_err());
    for (start, end, step) in [
        (0.0, f64::INFINITY, 1.0),
        (0.0, 1e300, 1.0),
        (f64::NAN, 1.0, 1.0),
        (0.0, 1.0, f64::NAN),
        (1e30, 2e30, 1.0),
    ] {
        assert!(matches!(
            Tensor::arange_step(start, end, step, cpu),
            Err(Error::RangeOverflow)
        ));
    }
    Ok(())
}

#[test]
fn reverse_arithmetic_truth_and_wrapping_powers() -> Result<()> {
    let x = Tensor::from_slice(&[2i32, -3, 4], [3], &Device::Cpu)?;
    assert_eq!(x.rsub_scalar(10i32)?.to_vec::<i32>()?, [8, 13, 6]);
    assert_eq!(x.rdiv_scalar(11i32)?.to_vec::<i32>()?, [5, -3, 2]);
    assert_eq!(x.powi_scalar(0)?.to_vec::<i32>()?, [1; 3]);
    assert_eq!(x.powi_scalar(3)?.to_vec::<i32>()?, [8, -27, 64]);
    assert_eq!(
        x.powi_scalar(32)?.to_vec::<i32>()?,
        [0, (-3i32).wrapping_pow(32), 0]
    );
    assert!(x.to_bool().is_err());
    assert!(x.get(0)?.to_bool()?);
    assert!(!Tensor::full(-0.0f32, (), &Device::Cpu)?.to_bool()?);
    assert!(matches!(
        x.zeros_like()?.rdiv_scalar(1i32),
        Err(Error::DivisionByZero { .. })
    ));
    assert!(matches!(
        x.rsub_scalar(0.5f32),
        Err(Error::DTypeMismatch { .. })
    ));
    Ok(())
}

#[test]
fn singleton_removal_preserves_storage_and_chunk_limits() -> Result<()> {
    let x = Tensor::arange(0i32, 12, &Device::Cpu)?
        .reshape([1, 3, 4, 1])?
        .narrow(2, 1, 1)?;
    let squeezed = x.squeeze_all()?;
    assert_eq!(squeezed.dims(), [3]);
    assert_eq!(squeezed.stride()?, [4]);
    assert_eq!(squeezed.layout()?.start_offset(), 1);
    assert!(squeezed.same_storage(&x));
    assert_eq!(squeezed.to_vec::<i32>()?, [1, 5, 9]);
    assert_eq!(squeezed.chunk(usize::MAX, 0)?.len(), 3);
    let huge = Tensor::zeros([usize::MAX, 0], DType::U8, &Device::Cpu)?;
    assert!(huge.chunk(usize::MAX, 0).is_err());
    assert!(x.repeat([1, usize::MAX, 1, 1]).is_err());
    assert_eq!(x.repeat([usize::MAX, 0])?.dims(), [usize::MAX, 0, 1, 1]);
    Ok(())
}

#[test]
fn vector_norm_handles_noncontiguous_extreme_values() -> Result<()> {
    for mag in [1e200f64, 1e-200] {
        let x = Tensor::full(mag, (), &Device::Cpu)?.broadcast_as([2])?;
        let norm = x.norm()?.to_scalar::<f64>()?;
        assert!((norm / mag - 2.0f64.sqrt()).abs() < 1e-12);
    }
    let inf = Tensor::full(f64::INFINITY, (), &Device::Cpu)?.broadcast_as([2])?;
    assert_eq!(inf.norm()?.to_scalar::<f64>()?, f64::INFINITY);
    Ok(())
}
