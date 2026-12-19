use rivet_core::{DType, Device, OpId, Result, Tensor};

#[test]
fn cpu_tensors_are_pjrt_resident() -> Result<()> {
    assert_eq!(Device::default(), Device::Cpu);
    assert_eq!(
        Device::Cpu.lowering_target(),
        rivet_core::LoweringTarget::Cpu
    );
    assert!(Device::Cpu.supports(OpId::Add, DType::F32));
    let x = Tensor::ones([3], DType::F32, &Device::Cpu)?;
    assert!(x.pjrt_buffer().is_ok());
    assert!(x.same_storage(&x.cpu()?));
    assert!(!x.same_storage(&x.copy_to(&Device::Cpu)?));
    assert_eq!(x.add(&x)?.to_vec1::<f32>()?, vec![2.; 3]);
    Ok(())
}

#[test]
fn cpu_strided_pack_and_cast() -> Result<()> {
    let x = Tensor::from_slice(&[0i32, 1, 2, 3, 4, 5], (2, 3), &Device::Cpu)?.transpose(0, 1)?;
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
        x.cpu()?.reshape(6)?.to_vec1::<i32>()?,
        vec![0, 3, 1, 4, 2, 5]
    );
    Ok(())
}

#[test]
fn exclusive_copy_publishes_a_pjrt_cpu_tensor() -> Result<()> {
    let dest = Tensor::zeros([3, 2], DType::F32, &Device::Cpu)?;
    let source = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], (3, 2), &Device::Cpu)?;
    let mut writable = dest.try_into_exclusive().unwrap();
    writable.copy_from(&source)?;
    let result = writable.into_tensor()?;
    assert!(result.pjrt_buffer().is_ok());
    assert_eq!(
        result.flip(&[0, 1])?.to_vec::<f32>()?,
        [6., 5., 4., 3., 2., 1.]
    );
    Ok(())
}

#[cfg(feature = "cuda-13")]
#[test]
fn cpu_cuda_transfer() -> Result<()> {
    if rivet_core::cuda_device_count()? == 0 {
        return Ok(());
    }
    let source = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?.transpose(0, 1)?;
    let slab = Tensor::arange(0i32, 24, &Device::Cpu)?.reshape((8, 3))?;
    for (start, count) in [(0, 2), (1, 4), (7, 1), (8, 0)] {
        let view = slab.narrow(0, start, count)?;
        let uploaded = view.cuda(0)?;
        assert_eq!(uploaded.dims(), view.dims());
        assert_eq!(uploaded.storage_len(), count * 3);
        assert_eq!(uploaded.cpu()?.to_vec::<i32>()?, view.to_vec::<i32>()?);
    }
    let gpu = source.cuda(0)?;
    assert!(gpu.cpu_slice::<f32>().is_err());
    for output in [
        Tensor::cat(&[&gpu, &gpu], 1)?,
        Tensor::stack(&[&gpu, &gpu], 1)?,
    ] {
        assert_eq!(output.device(), &Device::Cuda(0));
        assert_eq!(
            output.cpu()?.to_vec::<f32>()?,
            [1., 3., 1., 3., 2., 4., 2., 4.]
        );
    }
    assert_eq!(gpu.add(&gpu)?.cpu()?.to_vec::<f32>()?, [2., 6., 4., 8.]);
    Ok(())
}

#[test]
fn leading_join_packs_dense_offset_empty_and_strided_inputs() -> Result<()> {
    let x = Tensor::from_slice(&[0i64, 1, 2, 3, 4, 5], (3, 2), &Device::Cpu)?;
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
fn exported_pjrt_snapshot_retains_the_original_values() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3.], 3, &Device::Cpu)?;
    let snapshot = x.to_pjrt_buffer()?;
    let ptr = x.storage_base_ptr();
    let mut writable = x.try_into_exclusive().unwrap();
    writable.scale(2.)?;
    let changed = writable.into_tensor()?;
    assert_eq!(changed.to_vec1::<f32>()?, [2., 4., 6.]);
    assert_ne!(changed.storage_base_ptr(), ptr);
    assert_eq!(
        Tensor::from_pjrt_buffer(snapshot)?.to_vec1::<f32>()?,
        [1., 2., 3.]
    );
    Ok(())
}

#[test]
fn cpu_cast_is_owned_regardless_of_source() -> Result<()> {
    let source = Tensor::from_slice(&[1i32, 2, 3, 4], (2, 2), &Device::Cpu)?;
    let borrowed = Tensor::from_pjrt_buffer(source.to_pjrt_buffer()?)?;
    assert!(!borrowed.is_storage_unique());
    assert!(!borrowed.pjrt_buffer()?.can_donate());
    let owned = source.copy_to(&Device::Cpu)?;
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
    let base = Tensor::from_slice(&[0i32, 1, 2, 3, 4, 5, 6, 7], (4, 2), &Device::Cpu)?;
    let transpose = base.narrow(0, 1, 2)?.t()?;
    for source in [
        transpose,
        base.narrow(0, 2, 1)?.broadcast_as((3, 2))?,
        base.narrow(0, 2, 0)?,
    ] {
        let expected = source.to_vec::<i32>()?;
        let before = rivet_pjrt::PjrtClient::thread_execute_count();
        let cpu = source.cpu()?;
        assert_eq!(rivet_pjrt::PjrtClient::thread_execute_count(), before);
        assert!(cpu.same_storage(&base));
        assert_eq!(cpu.storage_base_ptr(), base.storage_base_ptr());
        assert_eq!(cpu.storage_len(), base.storage_len());
        assert_eq!(cpu.layout()?, source.layout()?);
        assert_eq!(cpu.to_vec::<i32>()?, expected);
        assert!(cpu.pjrt_buffer().is_err());
        let packed = Tensor::from_pjrt_buffer(cpu.to_pjrt_buffer()?)?;
        assert!(packed.is_contiguous());
        assert_eq!(packed.to_vec::<i32>()?, expected);
        let copy = source.copy_to(&Device::Cpu)?;
        assert!(!copy.same_storage(&source));
        assert!(copy.is_contiguous());
        assert_eq!(copy.to_vec::<i32>()?, expected);
    }
    Ok(())
}

#[test]
fn writes_detach_submitted_and_external_buffers() -> Result<()> {
    let input = Tensor::from_slice(&[2f32, 3.], 2, &Device::Cpu)?;
    let pending = input.square()?;
    let external = Tensor::from_aligned_buffer(
        rivet_core::AlignedBuffer::from_slice(&[2f32, 3.])?,
        2,
        &Device::Cpu,
    )?;
    for tensor in [input, external] {
        let old = tensor.storage_base_ptr();
        let mut exclusive = tensor.try_into_exclusive().unwrap();
        exclusive.scale(3.)?;
        let result = exclusive.into_tensor()?;
        assert_ne!(old, result.storage_base_ptr());
        assert_eq!(result.to_vec1::<f32>()?, [6., 9.]);
    }
    assert_eq!(pending.to_vec1::<f32>()?, [4., 9.]);
    Ok(())
}
