use rivet_core::{Error, Layout, Result, Shape};

#[test]
fn zero_axis_makes_even_an_overflowing_prefix_empty() -> Result<()> {
    for dims in [[usize::MAX, 2, 0], [usize::MAX, 0, 2], [0, usize::MAX, 2]] {
        let layout = Layout::contiguous(dims);
        assert_eq!(layout.as_ref().elem_count(), 0);
        assert_eq!(layout.as_ref().checked_elem_count()?, 0);
        assert_eq!(layout.as_ref().contiguous_offsets(), Some((0, 0)));
        assert_eq!(layout.as_ref().storage_bounds(), None);
        assert_eq!(layout.as_ref().strided_index().len(), 0);
        assert_eq!(layout.as_ref().strided_index().next(), None);
    }
    Ok(())
}

#[test]
fn contiguous_ranges_require_representable_lengths_and_end_offsets() {
    let oversized = Layout::contiguous([usize::MAX, 2]);
    assert_eq!(oversized.as_ref().elem_count(), usize::MAX);
    assert!(matches!(
        oversized.as_ref().checked_elem_count(),
        Err(Error::ShapeElementCountOverflow)
    ));
    assert_eq!(oversized.as_ref().contiguous_offsets(), None);

    let last = Layout::contiguous_with_offset((), usize::MAX);
    assert_eq!(
        last.as_ref().storage_bounds(),
        Some((usize::MAX, usize::MAX))
    );
    assert_eq!(last.as_ref().contiguous_offsets(), None);
}

#[test]
fn empty_contiguous_ranges_are_safe_to_slice_even_after_narrow() -> Result<()> {
    let tail = Layout::contiguous((2, 3))
        .as_ref()
        .narrow(0, 2, 0)?
        .as_ref()
        .narrow(1, 2, 1)?;
    assert_eq!(tail.start_offset(), 8);
    assert_eq!(tail.as_ref().contiguous_offsets(), Some((0, 0)));
    assert_eq!(tail.as_ref().storage_bounds(), None);

    let empty = Layout::new(Shape::from((0, 3)), vec![6, 2], usize::MAX)?;
    assert_eq!(empty.as_ref().contiguous_offsets(), None);
    assert!(matches!(
        empty.as_ref().narrow(1, 1, 1),
        Err(Error::StorageOutOfBounds)
    ));
    Ok(())
}

#[test]
fn zero_stride_views_preserve_the_nonzero_origin() -> Result<()> {
    let repeated = Layout::contiguous_with_offset((), 5)
        .as_ref()
        .broadcast_as([usize::MAX])?;
    assert_eq!(repeated.stride(), &[0]);
    assert_eq!(repeated.as_ref().storage_bounds(), Some((5, 5)));
    let last_pair = repeated.as_ref().narrow(0, usize::MAX - 2, 2)?;
    assert_eq!(
        last_pair.as_ref().strided_index().collect::<Vec<_>>(),
        [5, 5]
    );
    Ok(())
}

#[test]
fn zero_size_unfold_checks_the_number_of_empty_windows() -> Result<()> {
    let windows = Layout::contiguous(4).as_ref().unfold(0, 0, 2)?;
    assert_eq!(windows.dims(), &[3, 0]);
    assert_eq!(windows.stride(), &[2, 1]);
    assert_eq!(windows.as_ref().storage_bounds(), None);
    assert_eq!(
        Layout::contiguous(0).as_ref().unfold(0, 0, 1)?.dims(),
        &[1, 0]
    );

    let huge = Layout::contiguous(usize::MAX);
    assert!(matches!(
        huge.as_ref().unfold(0, 0, 1),
        Err(Error::ShapeElementCountOverflow)
    ));
    assert_eq!(
        huge.as_ref().unfold(0, 0, 2)?.dims(),
        &[usize::MAX / 2 + 1, 0]
    );
    assert_eq!(huge.as_ref().unfold(0, 1, 1)?.dims(), &[usize::MAX, 1]);
    let strided = Layout::new(Shape::from(2), vec![usize::MAX], 0)?;
    assert!(matches!(
        strided.as_ref().unfold(0, 1, 2),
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
    assert!(empty.layout()?.start_offset() > source.storage_len());
    assert!(empty.same_storage(&source));
    assert_eq!(empty.cpu_view()?.byte_offset, 0);
    assert!(empty.to_vec::<i32>()?.is_empty());
    assert_eq!(empty.force_contiguous()?.storage_len(), 0);
    assert_eq!(empty.copy()?.elem_count(), 0);
    Ok(())
}

#[test]
fn contiguous_strides_are_products_of_trailing_dimensions() {
    for (dims, expected) in [
        (vec![], vec![]),
        (vec![usize::MAX], vec![1]),
        (vec![2, 3, 4, 5], vec![60, 20, 5, 1]),
        (vec![4, 0, 7], vec![0, 7, 1]),
        (vec![0, usize::MAX, 2], vec![usize::MAX, 2, 1]),
    ] {
        assert_eq!(Shape::from(dims).stride_contiguous(), expected);
    }
}
