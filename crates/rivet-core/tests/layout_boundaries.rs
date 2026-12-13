use rivet_core::{Error, Layout, Result, Shape};

#[test]
fn zero_axis_makes_even_an_overflowing_prefix_empty() -> Result<()> {
    for dims in [[usize::MAX, 2, 0], [usize::MAX, 0, 2], [0, usize::MAX, 2]] {
        let layout = Layout::contiguous(dims);
        assert_eq!(layout.elem_count(), 0);
        assert_eq!(layout.checked_elem_count()?, 0);
        assert_eq!(layout.contiguous_offsets(), Some((0, 0)));
        assert_eq!(layout.storage_bounds(), None);
        assert_eq!(layout.strided_index().len(), 0);
        assert_eq!(layout.strided_index().next(), None);
    }
    Ok(())
}

#[test]
fn contiguous_ranges_require_representable_lengths_and_end_offsets() {
    let oversized = Layout::contiguous([usize::MAX, 2]);
    assert_eq!(oversized.elem_count(), usize::MAX);
    assert!(matches!(
        oversized.checked_elem_count(),
        Err(Error::ShapeElementCountOverflow)
    ));
    assert_eq!(oversized.contiguous_offsets(), None);

    let last = Layout::contiguous_with_offset((), usize::MAX);
    assert_eq!(last.storage_bounds(), Some((usize::MAX, usize::MAX)));
    assert_eq!(last.contiguous_offsets(), None);
}

#[test]
fn empty_contiguous_ranges_are_safe_to_slice_even_after_narrow() -> Result<()> {
    let tail = Layout::contiguous((2, 3))
        .narrow(0, 2, 0)?
        .narrow(1, 2, 1)?;
    assert_eq!(tail.start_offset(), 8);
    assert_eq!(tail.contiguous_offsets(), Some((0, 0)));
    assert_eq!(tail.storage_bounds(), None);

    let empty = Layout::new(Shape::from((0, 3)), vec![6, 2], usize::MAX)?;
    assert_eq!(empty.contiguous_offsets(), None);
    assert!(matches!(
        empty.narrow(1, 1, 1),
        Err(Error::StorageOutOfBounds)
    ));
    Ok(())
}

#[test]
fn zero_stride_views_preserve_the_nonzero_origin() -> Result<()> {
    let repeated = Layout::contiguous_with_offset((), 5).broadcast_as([usize::MAX])?;
    assert_eq!(repeated.stride(), &[0]);
    assert_eq!(repeated.storage_bounds(), Some((5, 5)));
    let last_pair = repeated.narrow(0, usize::MAX - 2, 2)?;
    assert_eq!(last_pair.strided_index().collect::<Vec<_>>(), [5, 5]);
    Ok(())
}

#[test]
fn zero_size_unfold_checks_the_number_of_empty_windows() -> Result<()> {
    let windows = Layout::contiguous(4).unfold(0, 0, 2)?;
    assert_eq!(windows.dims(), &[3, 0]);
    assert_eq!(windows.stride(), &[2, 1]);
    assert_eq!(windows.storage_bounds(), None);
    assert_eq!(Layout::contiguous(0).unfold(0, 0, 1)?.dims(), &[1, 0]);

    let huge = Layout::contiguous(usize::MAX);
    assert!(matches!(
        huge.unfold(0, 0, 1),
        Err(Error::ShapeElementCountOverflow)
    ));
    assert_eq!(huge.unfold(0, 0, 2)?.dims(), &[usize::MAX / 2 + 1, 0]);
    assert_eq!(huge.unfold(0, 1, 1)?.dims(), &[usize::MAX, 1]);
    let strided = Layout::new(Shape::from(2), vec![usize::MAX], 0)?;
    assert!(matches!(
        strided.unfold(0, 1, 2),
        Err(Error::StorageOutOfBounds)
    ));
    Ok(())
}

#[test]
fn checked_tensor_sizes_precede_allocation_and_materialization() -> Result<()> {
    use rivet_core::{DType, Device, Tensor};
    let cpu = &Device::Cpu;
    let max = usize::MAX;
    assert!(matches!(
        Tensor::zeros(max, DType::U8, cpu),
        Err(Error::AllocationFailed { .. })
    ));
    assert!(matches!(
        Tensor::ones(max, DType::F32, cpu),
        Err(Error::StorageOutOfBounds)
    ));
    assert!(matches!(
        Tensor::full(2i64, max, cpu),
        Err(Error::StorageOutOfBounds)
    ));
    let scalar = Tensor::full(3u32, (), cpu)?;
    assert!(matches!(
        scalar.broadcast_as(max),
        Err(Error::StorageOutOfBounds)
    ));
    let repeated = scalar.broadcast_as(max / 4)?;
    assert_eq!(repeated.storage_bytes(), 4);
    assert_eq!(repeated.logical_bytes(), (max / 4) * 4);
    assert_eq!(repeated.read_scalar_at::<u32>(max / 4 - 1)?, 3);
    assert!(matches!(
        repeated.to_vec::<u32>(),
        Err(Error::AllocationFailed { .. })
    ));
    assert!(repeated.force_contiguous().is_err());
    let empty = Tensor::ones([max, 2, 0], DType::U8, cpu)?;
    assert!(empty.to_vec::<u8>()?.is_empty());
    assert!(empty.to_vec3::<u8>().is_err());
    assert!(empty.reshape([max, 0])?.to_vec2::<u8>().is_err());
    assert_eq!(Tensor::cat(&[&empty, &empty], 2)?.dims(), empty.dims());
    Ok(())
}

#[test]
fn empty_tensor_past_storage_can_be_read_copied_and_exported() -> Result<()> {
    use rivet_core::{DType, Device, Tensor};
    let source = Tensor::ones((2, 3), DType::I32, &Device::Cpu)?;
    let empty = source.narrow(0, 2, 0)?.transpose(0, 1)?.get(1)?;
    assert!(empty.layout().start_offset() > source.storage_len());
    assert!(empty.same_storage(&source));
    assert_eq!(empty.cpu_view()?.byte_offset, 0);
    assert!(empty.to_vec::<i32>()?.is_empty());
    assert_eq!(empty.force_contiguous()?.storage_len(), 0);
    assert_eq!(empty.copy()?.elem_count(), 0);
    Ok(())
}
