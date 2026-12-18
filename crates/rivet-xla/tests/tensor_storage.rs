use rivet_core::{BackendKind, DType, Device, DeviceLocation, Storage, Tensor, make_ir};
use rivet_xla::{Result, XlaClient};

fn check(client: XlaClient, location: DeviceLocation) -> Result<()> {
    let d = client.device();
    assert_eq!(d.backend(), BackendKind::Xla);
    assert_eq!(d.location(), location);
    assert!(!d.same_device(&Device::Cpu));
    let x = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (2, 3), d)?;
    assert!(matches!(
        x.weak_storage().upgrade().as_deref(),
        Some(Storage::Xla(_))
    ));
    assert!(x.storage_base_ptr().is_null());
    assert!(x.cpu_view().is_err());
    assert!(x.to_vec::<f32>().is_err());
    assert!(x.is_uniquely_owned());
    assert_eq!(x.storage_layout()?, rivet_core::StorageLayout::Opaque);
    assert!(!x.supports_exclusive());
    assert_eq!(
        rivet_core::ExclusiveTensor::copy_from_tensor(&x).is_ok(),
        location == DeviceLocation::Cpu
    );
    let buf = client.put(&x)?;
    assert!(!x.is_uniquely_owned());
    let alias = buf.to_device_tensor()?;
    assert!(alias.same_storage(&x));
    assert!(x.pjrt_buffer()?.same_allocation(alias.pjrt_buffer()?));
    drop((alias, buf));
    assert!(x.is_uniquely_owned());
    check_primitives(&x)?;
    let y = x.t()?.narrow(0, 1, 2)?;
    assert!(x.same_storage(&y));
    assert!(y.pjrt_buffer().is_err());
    assert_eq!(y.cpu()?.to_vec::<f32>()?, [2., 5., 3., 6.]);
    assert_eq!(y.force_contiguous()?.pjrt_buffer()?.spec().dims, [2, 2]);
    let copy = y.copy()?;
    assert!(!copy.same_storage(&y));
    assert_eq!(copy.cpu()?.to_vec::<f32>()?, [2., 5., 3., 6.]);
    let square = client.jit(|xs| xs[0].square());
    for view in [
        x.t()?,
        x.narrow(0, 1, 1)?,
        x.reshape(6)?,
        y.clone(),
        x.narrow(0, 0, 1)?.broadcast_as((4, 3))?,
        x.reshape(6)?.unfold(0, 3, 1)?,
        x.narrow(0, 0, 0)?,
        x.get(0)?.get(1)?,
    ] {
        let host = view.cpu()?;
        let packed = client.put(&view)?.to_device_tensor()?;
        assert_eq!(packed.spec(), view.spec());
        assert_eq!(packed.cpu()?.to_vec::<f32>()?, host.to_vec::<f32>()?);
        let cast = view.to_dtype(DType::F64)?;
        assert_eq!(cast.device(), d);
        assert_eq!(
            cast.cpu()?.to_vec::<f64>()?,
            host.to_dtype(DType::F64)?.to_vec::<f64>()?
        );
        let result = square.call(std::slice::from_ref(&view))?;
        assert_eq!(result.spec(), view.spec());
        assert_eq!(
            result.cpu()?.to_vec::<f32>()?,
            host.square()?.to_vec::<f32>()?
        );
    }
    let exe = client.compile(&make_ir(
        |xs| xs[0].square(),
        std::slice::from_ref(x.spec()),
    )?)?;
    let ys = exe.run(std::slice::from_ref(&x))?;
    assert_eq!(ys[0].device(), d);
    let f = client.jit(|xs| xs[0].sum_all());
    let sum = f.call(&ys)?;
    assert_eq!(sum.device(), d);
    assert_eq!(sum.cpu()?.to_vec0::<f32>()?, 91.);
    assert!(sum.try_into_exclusive().is_err());
    assert_eq!(
        Tensor::ones((2, 2), DType::I32, d)?
            .cpu()?
            .to_vec::<i32>()?,
        [1; 4]
    );
    assert_eq!(Tensor::zeros((0, 3), DType::F32, d)?.cpu()?.dims(), [0, 3]);
    assert_eq!(Tensor::full(2i64, (), d)?.cpu()?.to_vec0::<i64>()?, 2);
    Ok(())
}

#[test]
fn xla_cpu_storage() -> Result<()> {
    assert!(Device::Cpu.same_location(&Device::xla_cpu()));
    assert_eq!(Device::Cpu.backend(), BackendKind::Native);
    check(XlaClient::cpu()?, DeviceLocation::Cpu)
}

#[cfg(feature = "cuda-13")]
#[test]
fn xla_cuda_storage() -> Result<()> {
    if XlaClient::cuda_device_count()? == 0 {
        return Ok(());
    }
    #[cfg(feature = "cubecl-cuda")]
    {
        let d = Device::Cuda(0);
        assert!(d.same_location(&Device::xla_cuda(0)));
        assert!(!d.same_device(&Device::xla_cuda(0)));
        assert_eq!(d.backend(), BackendKind::CubeCl);
        let x = Tensor::from_slice(&[2i32, 4], 2, &d)?;
        let y = x.to_device(&Device::xla_cuda(0))?;
        assert_eq!(y.to_device(&d)?.cpu()?.to_vec::<i32>()?, [2, 4]);
    }
    check(XlaClient::cuda(0)?, DeviceLocation::Cuda(0))
}

fn check_primitives(x: &Tensor) -> Result<()> {
    use rivet_core::{OpId, PrimitiveOp, bind, grad, primitives};
    assert!(x.device().supports(OpId::Mul, DType::F32));
    assert!(x.device().supports(OpId::Transpose, DType::F32));
    assert!(!x.device().supports(OpId::Exp, DType::I64));
    assert!(x.device().supports(OpId::Cumsum, DType::F32));
    for result in [
        bind(primitives::Mul, [x, x], ())?,
        PrimitiveOp::eager(primitives::Mul, [x, x], ())?,
        x.mul(x)?,
        x.square()?,
    ] {
        assert_eq!(result.spec(), x.spec());
        assert_eq!(result.cpu()?.to_vec::<f32>()?, [1., 4., 9., 16., 25., 36.]);
    }
    let m = x.matmul(&x.t()?)?;
    assert_eq!(m.device(), x.device());
    assert_eq!(m.cpu()?.to_vec::<f32>()?, [14., 32., 32., 77.]);
    for coefficient in [2f32, 3., 2.] {
        let y = x.t()?.mul_scalar(coefficient)?.sum_all()?;
        assert_eq!(y.cpu()?.to_vec0::<f32>()?, 21. * coefficient);
    }
    let dx = grad(|v| v.square()?.sum_all(), x)?;
    assert_eq!(dx.device(), x.device());
    assert_eq!(dx.cpu()?.to_vec::<f32>()?, [2., 4., 6., 8., 10., 12.]);
    assert!(matches!(
        x.add(&x.cpu()?),
        Err(rivet_core::Error::DeviceMismatch)
    ));
    assert!(x.add(&x.t()?).is_err());
    if x.device() == &Device::xla_cpu() {
        assert_eq!(
            x.flip(&[0])?.cpu()?.to_vec::<f32>()?,
            [4., 5., 6., 1., 2., 3.]
        );
    } else {
        assert!(matches!(
            x.flip(&[0]),
            Err(rivet_core::Error::UnsupportedBackendOperation { op: "flip" })
        ));
    }
    let one = Tensor::full(1i64, (), x.device())?;
    for offset in [1i64 << 54, (1i64 << 54) + 1] {
        assert_eq!(one.add_scalar(offset)?.cpu()?.to_vec0::<i64>()?, offset + 1);
    }
    Ok(())
}
