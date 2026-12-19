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

#[test]
fn leading_join_packs_dense_offset_empty_and_strided_inputs() -> Result<()> {
    let x = Tensor::from_slice(&[0i64, 1, 2, 3, 4, 5], (3, 2), &Device::Host)?;
    let dense = x.narrow(0, 1, 2)?;
    let transposed = dense.transpose(0, 1)?;
    let repeated = x.narrow(0, 0, 1)?.broadcast_as([2, 2])?;
    let empty = x.narrow(0, 3, 0)?;
    let stacked = Tensor::stack(&[&dense, &transposed, &repeated], 0)?;
    let cat = Tensor::cat(&[&empty, &dense, &transposed, &repeated, &empty], 0)?;
    assert_eq!(stacked.dims(), [3, 2, 2]);
    assert_eq!(cat.dims(), [6, 2]);
    for out in [stacked, cat] {
        assert!(out.is_contiguous());
        assert!(!out.same_storage(&x));
        assert_eq!(out.to_vec::<i64>()?, [2, 3, 4, 5, 2, 4, 3, 5, 0, 1, 0, 1]);
    }
    assert_eq!(Tensor::stack(&[&empty, &empty], 0)?.dims(), [2, 0, 2]);
    let scalar = x.get(0)?.get(1)?;
    assert_eq!(
        Tensor::stack(&[&scalar, &scalar], 0)?.to_vec1::<i64>()?,
        [1, 1]
    );
    assert!(Tensor::stack(&[&dense, &x], 0).is_err());
    Ok(())
}

#[test]
fn host_export_and_cpu_import_retain_the_same_owner() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3.], 3, &Device::Host)?;
    let weak = x.weak_storage();
    let ptr = x.storage_base_ptr();
    let host = x.host_buffer()?;
    let y = host.to_tensor(3)?;
    assert!(weak.ptr_eq(&y.weak_storage()));
    drop(y);
    let cpu = x.cpu()?;
    assert_eq!(cpu.storage_base_ptr(), ptr);
    assert!(weak.ptr_eq(&cpu.host_buffer()?.to_tensor(3)?.weak_storage()));
    drop(host);
    let x = x.try_into_exclusive().unwrap_err();
    let snapshot = cpu.to_pjrt_buffer()?;
    let mut writable = cpu.try_into_exclusive().unwrap();
    writable.scale(2.)?;
    let changed = writable.into_tensor()?;
    assert_eq!(changed.to_vec1::<f32>()?, [2., 4., 6.]);
    assert_eq!(x.to_vec1::<f32>()?, [1., 2., 3.]);
    assert_ne!(changed.storage_base_ptr(), ptr);
    drop(x);
    assert!(weak.upgrade().is_some());
    assert_eq!(snapshot.cpu_bytes().unwrap().as_ptr(), ptr);
    drop(snapshot);
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn cpu_cast_is_owned_regardless_of_source() -> Result<()> {
    let host = Tensor::from_slice(&[1i32, 2, 3, 4], (2, 2), &Device::Host)?;
    let borrowed = host.cpu()?;
    assert!(!borrowed.is_storage_unique());
    assert!(!borrowed.pjrt_buffer()?.can_donate());
    let owned = host.copy_to(&Device::Cpu)?;
    assert!(owned.pjrt_buffer()?.can_donate());
    for tensor in [borrowed, owned] {
        let cast = tensor.t()?.to_dtype(DType::F32)?;
        assert!(cast.pjrt_buffer()?.can_donate());
        assert_eq!(cast.to_vec::<f32>()?, [1., 3., 2., 4.]);
        let snapshot = cast.to_pjrt_buffer()?;
        let mut write = cast.try_into_exclusive().unwrap();
        write.scale(2.)?;
        assert_eq!(write.into_tensor()?.to_vec::<f32>()?, [2., 6., 4., 8.]);
        assert_eq!(
            Tensor::from_pjrt_buffer(snapshot)?.to_vec::<f32>()?,
            [1., 3., 2., 4.]
        );
    }
    Ok(())
}

#[test]
fn cpu_import_retains_physical_backing_until_logical_export() -> Result<()> {
    let base = Tensor::from_slice(&[0i32, 1, 2, 3, 4, 5, 6, 7], (4, 2), &Device::Host)?;
    let transpose = base.narrow(0, 1, 2)?.t()?;
    for host in [
        transpose,
        base.narrow(0, 2, 1)?.broadcast_as((3, 2))?,
        base.narrow(0, 2, 0)?,
    ] {
        let expected = host.to_vec::<i32>()?;
        let before = rivet_pjrt::PjrtClient::thread_execute_count();
        let cpu = host.cpu()?;
        assert_eq!(rivet_pjrt::PjrtClient::thread_execute_count(), before);
        assert!(cpu.same_storage(&base));
        assert_eq!(cpu.storage_base_ptr(), base.storage_base_ptr());
        assert_eq!(cpu.storage_len(), base.storage_len());
        assert_eq!(cpu.layout()?, host.layout()?);
        assert_eq!(cpu.to_vec::<i32>()?, expected);
        assert!(cpu.pjrt_buffer().is_err());
        let packed = Tensor::from_pjrt_buffer(cpu.to_pjrt_buffer()?)?;
        assert!(packed.is_contiguous());
        assert_eq!(packed.to_vec::<i32>()?, expected);
        let copy = host.copy_to(&Device::Cpu)?;
        assert!(!copy.same_storage(&host));
        assert!(copy.is_contiguous());
        assert_eq!(copy.to_vec::<i32>()?, expected);
    }
    Ok(())
}
