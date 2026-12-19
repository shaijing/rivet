use rivet_core::{DType, Device, Result, Tensor};

const CPU: Device = Device::Cpu;

#[test]
fn tensordot_axis_order_and_empty_contracts() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], [2, 3], &CPU)?;
    let y = x.transpose(0, 1)?;
    assert_eq!(
        x.tensordot_axes(&y, 1)?.to_vec::<f32>()?,
        [14., 32., 32., 77.]
    );
    assert_eq!(x.tensordot(&y, &[-1, 0], &[0, 1])?.to_vec0::<f32>()?, 91.);
    assert_eq!(x.tensordot_axes(&y, 0)?.dims(), [2, 3, 3, 2]);
    let z = Tensor::zeros([2, 0], DType::F32, &CPU)?;
    assert_eq!(
        z.tensordot_axes(&z.transpose(0, 1)?, 1)?.to_vec::<f32>()?,
        [0.; 4]
    );
    assert!(x.tensordot(&y, &[0, -2], &[0, 1]).is_err());
    assert!(x.tensordot_axes(&x, 1).is_err());
    Ok(())
}

#[test]
fn einsum_diagonal_views_and_batched_contraction() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6., 7., 8.], [2, 2, 2], &CPU)?;
    let d = Tensor::einsum("iii->i", &[&x])?;
    assert!(d.same_storage(&x));
    assert_eq!(d.to_vec::<f64>()?, [1., 8.]);
    assert_eq!(Tensor::einsum("i...i", &[&x])?.to_vec::<f64>()?, [7., 11.]);
    let y = x.get(0)?;
    assert_eq!(Tensor::einsum("ii", &[&y])?.to_vec0::<f64>()?, 5.);
    assert_eq!(
        Tensor::einsum("...ij, ...jk -> ...ik", &[&x, &y])?.to_vec::<f64>()?,
        [7., 10., 15., 22., 23., 34., 31., 46.]
    );
    assert_eq!(
        Tensor::einsum("ij,jk,kl->il", &[&y, &y, &y])?.to_vec::<f64>()?,
        [37., 54., 81., 118.]
    );
    assert_eq!(
        Tensor::einsum("ij,ij,ij->", &[&y, &y, &y])?.to_vec0::<f64>()?,
        100.
    );
    for eq in ["i...i...", "aa->a", "ijk->xx", "ijk->iij", "ij", "i1k"] {
        assert!(Tensor::einsum(eq, &[&x]).is_err());
    }
    Ok(())
}

#[test]
fn feature_norm_strides_and_large_dynamic_range() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 2], &CPU)?.transpose(0, 1)?;
    let w = Tensor::from_slice(&[2f64, 3.], [2], &CPU)?;
    let bias = Tensor::from_slice(&[1f64], [1], &CPU)?;
    let result = x.layer_norm(&[2], Some(&w), Some(&bias), 3.)?;
    assert_eq!(result.to_vec::<f64>()?, [0., 2.5, 0., 2.5]);
    let constant = Tensor::from_slice(&[f64::MAX; 2], [2], &CPU)?;
    assert_eq!(
        constant
            .layer_norm(&[2], None, None, f64::MIN_POSITIVE)?
            .to_vec::<f64>()?,
        [0.; 2]
    );
    let huge = Tensor::from_slice(&[1e300f64, -1e300, 1e16, 1e16 + 2.], [2, 2], &CPU)?;
    assert_eq!(
        huge.layer_norm(&[2], None, None, 1e-20)?.to_vec::<f64>()?,
        [1., -1., -1., 1.]
    );
    assert_eq!(
        huge.get(0)?.rms_norm(&[2], None, 1e-5)?.to_vec::<f64>()?,
        [1., -1.]
    );
    assert!(x.rms_norm(&[1], None, 1e-5).is_err());
    assert!(x.layer_norm(&[2], None, None, f64::NAN).is_err());
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = x.to_dtype(dtype)?;
        assert_eq!(x.layer_norm(&[2], None, None, 3.)?.dtype(), dtype);
        assert_eq!(
            Tensor::einsum("ij,ji->", &[&x, &x])?
                .to_dtype(DType::F64)?
                .to_vec0::<f64>()?,
            29.
        );
    }
    Ok(())
}
