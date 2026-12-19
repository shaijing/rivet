use rivet_core::{DType, Device, OpId, Result, Tensor};

#[test]
fn host_is_explicit_and_has_no_compute_backend() -> Result<()> {
    assert_eq!(Device::default(), Device::Cpu);
    assert!(Device::Host.lowering_target().is_none());
    assert!(!Device::Host.supports(OpId::Add, DType::F32));
    let x = Tensor::ones([3], DType::F32, &Device::Host)?;
    assert!(x.pjrt_buffer().is_err());
    assert!(x.to_pjrt_buffer().is_err());
    assert!(x.add(&x).is_err());
    assert!(x.sin().is_err());
    let cpu = x.cpu()?;
    assert!(cpu.pjrt_buffer().is_ok());
    assert!(x.same_storage(&cpu));
    assert!(!x.same_storage(&x.copy_to(&Device::Cpu)?));
    let result = cpu.add(&cpu)?.host()?;
    assert_eq!(result.device(), &Device::Host);
    assert_eq!(result.to_vec1::<f32>()?, vec![2.; 3]);
    Ok(())
}

#[test]
fn host_strided_pack_and_cast() -> Result<()> {
    let x = Tensor::from_slice(&[0i32, 1, 2, 3, 4, 5], (2, 3), &Device::Host)?.transpose(0, 1)?;
    let y = x.narrow(0, 1, 2)?;
    let stacked = Tensor::stack(&[&y, &y], 1)?;
    assert_eq!(stacked.dims(), &[2, 2, 2]);
    assert_eq!(
        stacked.reshape(8)?.to_vec1::<i32>()?,
        vec![1, 4, 1, 4, 2, 5, 2, 5]
    );
    let cat = Tensor::cat(&[&x, &x.narrow(1, 0, 0)?], 1)?;
    assert_eq!(
        cat.to_dtype(DType::F32)?.reshape(6)?.to_vec1::<f32>()?,
        vec![0., 3., 1., 4., 2., 5.]
    );
    assert_eq!(
        x.cpu()?.host()?.reshape(6)?.to_vec1::<i32>()?,
        vec![0, 3, 1, 4, 2, 5]
    );
    Ok(())
}

#[test]
fn host_exclusive_copy_updates_only_view_elements() -> Result<()> {
    let dest = Tensor::zeros([2, 3], DType::I32, &Device::Host)?.transpose(0, 1)?;
    let source = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6], (3, 2), &Device::Host)?;
    let mut writable = dest.try_into_exclusive().unwrap();
    writable.copy_from(&source)?;
    let result = writable.into_tensor()?;
    assert_eq!(result.device(), &Device::Host);
    assert_eq!(result.to_vec::<i32>()?, [1, 2, 3, 4, 5, 6]);
    assert_eq!(result.flip(&[0, 1])?.to_vec::<i32>()?, [6, 5, 4, 3, 2, 1]);
    Ok(())
}

#[cfg(feature = "cuda-13")]
#[test]
fn host_cuda_transfer() -> Result<()> {
    if rivet_core::cuda_device_count()? == 0 {
        return Ok(());
    }
    let host = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Host)?.transpose(0, 1)?;
    let gpu = host.cuda(0)?;
    assert_eq!(gpu.add(&gpu)?.host()?.to_vec::<f32>()?, [2., 6., 4., 8.]);
    Ok(())
}
