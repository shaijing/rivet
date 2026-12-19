use rivet_core::{DType, Device, Result, Tensor};

const CPU: Device = Device::Cpu;

#[test]
fn masks_and_batch_copies_are_logical() -> Result<()> {
    let t = Tensor::from_vec(vec![0., -1., f64::NAN, 0.], (2, 2), &CPU)?.transpose(0, 1)?;
    assert_eq!(t.to_mask()?.to_vec::<u8>()?, [0, 1, 1, 0]);
    let batch = Tensor::copy_many_to(&[t.clone(), t.clone()], &CPU)?;
    assert!(!batch[0].same_storage(&batch[1]));
    assert!(!batch[0].same_storage(&t));
    assert!(batch[0].is_contiguous());
    assert_eq!(batch[0].to_vec::<f64>()?[2], -1.);
    Ok(())
}

#[test]
fn affine_rounding_and_validation() -> Result<()> {
    let t = Tensor::from_vec(vec![-1000., -1.5, -0.5, 0.5, 1.5, 1000.], 6, &CPU)?;
    let s = Tensor::full(1f32, (), &CPU)?;
    let z = Tensor::full(3i32, (), &CPU)?;
    let codes = t.quantize(&s, &z, None)?;
    assert_eq!(codes.to_vec::<u8>()?, [0, 1, 3, 3, 5, 255]);
    assert_eq!(
        codes
            .dequantize(&s, &z, None, DType::F32)?
            .to_vec::<f32>()?,
        [-3., -2., 0., 0., 2., 252.]
    );
    assert!(
        t.quantize(&s, &Tensor::full(-1i32, (), &CPU)?, None)
            .is_err()
    );
    assert!(t.quantize(&s, &z, Some(0)).is_err());
    assert!(codes.quantize_dynamic(None).is_err());
    assert!(codes.dequantize(&s, &z, None, DType::U8).is_err());
    Ok(())
}

#[test]
fn dynamic_ranges_are_per_channel() -> Result<()> {
    let t = Tensor::from_vec(vec![-255., 0., 0., 510., 0., 0.], (3, 2), &CPU)?.transpose(0, 1)?;
    let (q, s, z) = t.quantize_dynamic(Some(-1))?;
    assert_eq!(s.to_vec::<f64>()?, [1., 2., 1.]);
    assert_eq!(z.to_vec::<u8>()?, [255, 0, 0]);
    assert_eq!(
        q.dequantize(&s, &z, Some(1), DType::F64)?.to_vec::<f64>()?,
        t.to_vec::<f64>()?
    );
    for v in [f64::from_bits(1), f64::MAX] {
        let t = Tensor::from_vec(vec![-v, v], 2, &CPU)?;
        let (_, s, _) = t.quantize_dynamic(None)?;
        let scale = s.to_vec::<f64>()?[0];
        assert!(scale.is_finite() && scale > 0.);
    }
    Ok(())
}
