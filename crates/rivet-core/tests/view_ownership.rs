use rivet_core::{Device, Result, Tensor, TensorIndex::Slice};

#[test]
fn small_slices_retain_the_source_until_the_last_alias_is_released() -> Result<()> {
    let source = Tensor::arange(0i32, 1000, &Device::Cpu)?;
    let weak = source.weak_storage();
    let tiny = source.slice(&[Slice {
        start: Some(8),
        stop: Some(12),
        step: 2,
    }])?;
    let source = source
        .try_into_exclusive()
        .expect_err("the slice still borrows storage");
    drop(source);
    assert!(weak.upgrade().is_some());
    assert_eq!(tiny.storage_bytes(), 4000);
    assert_eq!(tiny.logical_bytes(), 8);
    assert!(tiny.to_dtype(tiny.dtype())?.same_storage(&tiny));
    assert!(tiny.to_device(&Device::Cpu)?.same_storage(&tiny));
    let copy = tiny.copy()?;
    assert!(!copy.same_storage(&tiny));
    assert_eq!(copy.layout()?, tiny.layout()?);
    assert_eq!(copy.storage_bytes(), tiny.storage_bytes());
    let compact = tiny.contiguous()?;
    assert_eq!(compact.storage_bytes(), 8);
    assert!(compact.contiguous()?.same_storage(&compact));
    assert!(!compact.force_contiguous()?.same_storage(&compact));
    let exclusive = tiny.try_into_exclusive().expect("the last alias is gone");
    drop(exclusive);
    assert!(weak.upgrade().is_none());
    assert_eq!(copy.to_vec::<i32>()?, [8, 10]);
    assert_eq!(compact.to_vec::<i32>()?, [8, 10]);
    Ok(())
}

#[test]
fn layout_borrows_the_spec_and_preserves_offsets_across_ownership_changes() -> Result<()> {
    let source = Tensor::arange(0i32, 12, &Device::Cpu)?.reshape((3, 4))?;
    let view = source.narrow(0, 1, 2)?.transpose(0, 1)?;
    let layout: rivet_core::LayoutRef<'_> = view.layout()?;
    assert!(std::ptr::eq(layout.shape(), &view.spec().shape));
    assert!(std::ptr::eq(layout.stride(), view.stride()?));
    assert_eq!(layout.dims(), &[4, 2]);
    assert_eq!(layout.stride(), &[1, 4]);
    assert_eq!(layout.start_offset(), 4);
    assert_eq!(
        layout.strided_index().collect::<Vec<_>>(),
        [4, 8, 5, 9, 6, 10, 7, 11]
    );
    let owned = layout.to_owned();
    assert_eq!(owned.as_ref(), layout);
    let id = view.id();
    let view = view
        .try_into_exclusive()
        .expect_err("source aliases the view");
    assert_eq!(view.id(), id);
    assert_eq!(view.layout()?, owned.as_ref());
    drop(source);
    let shape_ptr = view.dims().as_ptr();
    let stride_ptr = view.stride()?.as_ptr();
    let storage_ptr = view.storage_base_ptr();
    let exclusive = view.try_into_exclusive().expect("sole owner");
    assert_eq!(exclusive.layout(), owned.as_ref());
    assert!(std::ptr::eq(
        exclusive.layout().shape(),
        &exclusive.spec().shape
    ));
    assert_eq!(exclusive.dims().as_ptr(), shape_ptr);
    assert_eq!(exclusive.stride().as_ptr(), stride_ptr);
    let restored = exclusive.into_tensor().expect("restore tensor");
    assert_ne!(restored.id(), id);
    assert_eq!(restored.storage_base_ptr(), storage_ptr);
    assert_eq!(restored.dims().as_ptr(), shape_ptr);
    assert_eq!(restored.stride()?.as_ptr(), stride_ptr);
    assert_eq!(restored.layout()?, owned.as_ref());
    assert_eq!(restored.to_vec::<i32>()?, [4, 8, 5, 9, 6, 10, 7, 11]);
    let (storage, physical, spec) = restored
        .try_into_exclusive()
        .expect("sole owner")
        .into_parts();
    assert_eq!(storage.len(), 12);
    assert_eq!(physical, *owned.as_ref().strided_layout());
    assert_eq!(spec.dims(), &[4, 2]);
    assert_eq!(spec.dtype, rivet_core::DType::I32);
    assert_eq!(spec.device, Device::Cpu);
    Ok(())
}

#[test]
fn exclusive_access_requires_non_overlapping_native_storage() -> Result<()> {
    use rivet_core::{ExclusiveTensor, StorageLayout};
    let views = [
        Tensor::arange(0i32, 3, &Device::Cpu)?.broadcast_as((2, 3))?,
        Tensor::arange(0i32, 6, &Device::Cpu)?.unfold(0, 3, 1)?,
    ];
    for view in views {
        assert!(view.is_uniquely_owned());
        assert_eq!(
            view.storage_layout()?,
            StorageLayout::Strided(view.layout()?)
        );
        assert!(!view.supports_exclusive());
        let view = view.try_into_exclusive().expect_err("overlapping elements");
        let private = ExclusiveTensor::copy_from_tensor(&view)?;
        assert_eq!(
            private.storage_layout(),
            StorageLayout::Strided(private.layout())
        );
        assert!(private.layout().is_contiguous());
    }
    let views = [
        Tensor::arange(0i32, 6, &Device::Cpu)?.unfold(0, 2, 3)?,
        Tensor::arange(0i32, 6, &Device::Cpu)?.narrow(0, 0, 0)?,
    ];
    for view in views {
        assert!(view.supports_exclusive());
        view.try_into_exclusive()
            .expect("unique non-overlapping view");
    }
    Ok(())
}

#[test]
fn storage_clone_and_weak_upgrade_share_the_allocation() -> Result<()> {
    {
        let device = Device::Cpu;
        let x = Tensor::from_slice(&[1i32, 2, 3], 3, &device)?;
        let weak = x.weak_storage();
        let storage = weak.upgrade().unwrap();
        let alias = Tensor::from_storage(storage.clone(), 3, &device)?;
        assert!(x.same_storage(&alias));
        assert!(weak.ptr_eq(&alias.weak_storage()));
        assert!(!x.is_storage_unique());
        drop(storage);
        let x = x.try_into_exclusive().unwrap_err();
        drop(alias);
        assert!(x.is_storage_unique());
        let ptr = x.storage_base_ptr();
        let exclusive = x.try_into_exclusive().unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(exclusive.into_tensor()?.storage_base_ptr(), ptr);
    }
    Ok(())
}

#[test]
fn pjrt_views_exclude_writes_while_aliased() -> Result<()> {
    let a = Tensor::from_slice(&[2f32, 4.], 2, &Device::Cpu)?;
    let b = Tensor::from_pjrt_buffer(a.to_pjrt_buffer()?)?;
    assert!(a.same_storage(&b));
    let a = a.try_into_exclusive().unwrap_err();
    assert_eq!(b.to_vec1::<f32>()?, [2., 4.]);
    drop(b);
    let mut exclusive = a.try_into_exclusive().unwrap();
    exclusive.scale(2.)?;
    assert_eq!(exclusive.into_tensor()?.to_vec1::<f32>()?, [4., 8.]);
    Ok(())
}

#[test]
fn exclusive_copy_moves_the_tensor_count_between_allocations() -> Result<()> {
    let source = Tensor::from_slice(&[1f32, 2.], 2, &Device::Cpu)?;
    let snapshot = source.weak_storage().upgrade().unwrap();
    let mut writer = source.try_into_exclusive().unwrap();
    let old = Tensor::from_pjrt_buffer(snapshot)?;
    let old = old.try_into_exclusive().unwrap_err();
    writer.scale(3.)?;
    let old = old.try_into_exclusive().unwrap().into_tensor()?;
    let changed = writer.into_tensor()?;
    assert!(!old.same_storage(&changed));
    assert_eq!(old.to_vec1::<f32>()?, [1., 2.]);
    assert_eq!(changed.to_vec1::<f32>()?, [3., 6.]);
    let (buffer, _, _) = changed.try_into_exclusive().unwrap().into_parts();
    let restored = Tensor::from_pjrt_buffer(buffer)?;
    restored.try_into_exclusive().unwrap();
    Ok(())
}
