#![cfg(feature = "cuda")]
use rivet_core::{DType, Device, Error, OpId, OpParams, Result, Tensor, cuda_device_count};

#[test]
fn cuda_checks_inputs() -> Result<()> {
    let a = Tensor::ones((2, 2), DType::F32, &Device::Cpu)?;
    assert!(a.cuda(cuda_device_count()).is_err());
    assert!(!Device::Cuda(0).supports(OpId::Matmul, DType::I64));
    Ok(())
}

#[test]
fn resident_cuda_ops() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let a = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], (2, 3), &Device::Cpu)?;
    let x = a.cuda(0)?;
    let y = a.t()?.cuda(0)?;
    assert!(x.add(&y).is_err());
    assert!(x.matmul(&x).is_err());
    let z = x.matmul(&y)?;
    assert_eq!(z.dims(), &[2, 2]);
    assert_eq!(
        z.add(&z)?
            .sub(&z)?
            .mul(&z)?
            .div(&z)?
            .cpu()?
            .to_vec::<f32>()?,
        [14., 32., 32., 77.]
    );
    let empty = Tensor::zeros((2, 0), DType::F32, &Device::Cpu)?;
    let e = empty.cuda(0)?;
    assert_eq!(e.add(&e)?.cpu()?.dims(), &[2, 0]);
    assert_eq!(
        e.matmul(&empty.t()?.cuda(0)?)?.cpu()?.to_vec::<f32>()?,
        [0.; 4]
    );
    Ok(())
}

#[test]
fn cuda_tensor_views_and_transfers() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let gpu = Device::Cuda(0);
    assert!(gpu.supports(OpId::Add, DType::F32));
    assert!(gpu.supports(OpId::Add, DType::F64));
    let x = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], (2, 3), &gpu)?;
    assert_eq!(x.device(), &gpu);
    let t = x.t()?;
    assert!(x.same_storage(&t));
    assert!(x.cpu_view().is_err());
    assert!(x.clone().try_into_exclusive().is_err());
    assert!(matches!(
        x.contains_nan(),
        Err(Error::UnsupportedBackendOperation { op: "contains_nan" })
    ));
    assert!(matches!(
        x.neg(),
        Err(Error::UnsupportedBackendOperation { op: "neg" })
    ));
    assert!(matches!(
        x.sum_dims(&[], false),
        Err(Error::UnsupportedBackendOperation { op: "sum_dims" })
    ));
    assert!(matches!(
        Tensor::apply(OpId::Svd, &[&x], &OpParams::None),
        Err(Error::UnsupportedBackendOperation { op: "svd" })
    ));
    let ints = x.to_dtype(DType::I32)?;
    assert!(matches!(
        ints.div(&ints),
        Err(Error::UnsupportedDTypeForOp {
            op: "div",
            dtype: DType::I32
        })
    ));
    assert!(x.add(&x.cpu()?).is_err());
    let c = t.contiguous()?;
    assert!(!t.same_storage(&c));
    assert_eq!(c.cpu()?.to_vec::<f32>()?, [1., 4., 2., 5., 3., 6.]);
    let copy = t.copy()?;
    assert_eq!(copy.stride(), t.stride());
    assert!(!copy.same_storage(&t));
    assert_eq!(copy.cpu()?.to_vec::<f32>()?, c.cpu()?.to_vec::<f32>()?);
    let b = Tensor::ones(2, DType::F32, &gpu)?;
    assert_eq!(
        t.broadcast_add(&b)?.cpu()?.to_vec::<f32>()?,
        [2., 5., 3., 6., 4., 7.]
    );
    assert_eq!(x.matmul(&t)?.cpu()?.to_vec::<f32>()?, [14., 32., 32., 77.]);
    assert_eq!(x.narrow(1, 1, 2)?.cpu()?.to_vec::<f32>()?, [2., 3., 5., 6.]);
    gpu.synchronize()
}

#[test]
fn cuda_storage_preserves_bits_and_element_offsets() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    use half::{bf16, f16};
    let gpu = Device::Cuda(0);
    macro_rules! check {
        ($ty:ty, $values:expr) => {{
            let values: [$ty; 4] = $values;
            let x = Tensor::from_slice(&values, (2, 2), &gpu)?;
            let host = Tensor::from_slice(&values, (2, 2), &Device::Cpu)?;
            assert_eq!(x.dtype(), host.dtype());
            assert_eq!(x.storage_bytes(), size_of_val(&values));
            let same_bits = |a: &Tensor, b: &Tensor| -> Result<()> {
                let actual = a.cpu()?.to_vec::<$ty>()?;
                let expected = b.to_vec::<$ty>()?;
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(a.to_ne_bytes(), b.to_ne_bytes());
                }
                Ok(())
            };
            same_bits(&x, &host)?;
            same_bits(&x.t()?.contiguous()?, &host.t()?)?;
            same_bits(&x.t()?.copy()?, &host.t()?)?;
            same_bits(&host.t()?.cuda(0)?, &host.t()?)?;
            same_bits(&x.narrow(1, 1, 1)?, &host.narrow(1, 1, 1)?)?;
            let empty = Tensor::zeros((0, 3), x.dtype(), &gpu)?.cpu()?;
            assert_eq!(empty.dtype(), x.dtype());
            assert_eq!(empty.dims(), [0, 3]);
        }};
    }
    check!(u8, [0, 1, 128, u8::MAX]);
    check!(u32, [0, 1, 1 << 31, u32::MAX]);
    check!(i16, [i16::MIN, -1, 0, i16::MAX]);
    check!(i32, [i32::MIN, -1, 0, i32::MAX]);
    check!(i64, [i64::MIN, -1, (1 << 53) + 1, i64::MAX]);
    check!(
        f16,
        [
            f16::from_bits(1),
            f16::NEG_ZERO,
            f16::from_bits(0x7e23),
            f16::INFINITY
        ]
    );
    check!(
        bf16,
        [
            bf16::from_bits(1),
            bf16::NEG_ZERO,
            bf16::from_bits(0x7fc5),
            bf16::INFINITY
        ]
    );
    check!(
        f32,
        [
            f32::from_bits(1),
            -0.,
            f32::from_bits(0x7fc01234),
            f32::INFINITY
        ]
    );
    check!(
        f64,
        [
            f64::from_bits(1),
            -0.,
            f64::from_bits(0x7ff8000000001234),
            f64::INFINITY
        ]
    );
    Ok(())
}
