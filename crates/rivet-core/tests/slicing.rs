use rivet_core::{
    DType, Device, Error, Result, Tensor, TensorIndex,
    TensorIndex::{Ellipsis, Index, NewAxis, Slice},
};

fn range(start: Option<isize>, stop: Option<isize>, step: isize) -> TensorIndex {
    Slice { start, stop, step }
}

#[test]
fn stepped_slice_preserves_view_and_inserts_axes() -> Result<()> {
    let input = Tensor::arange(0i32, 36, &Device::Cpu)?.reshape([2, 6, 3])?;
    let view = input.slice(&[
        range(None, None, 1),
        range(Some(1), Some(5), 2),
        Ellipsis,
        NewAxis,
    ])?;
    assert!(view.same_storage(&input));
    assert_eq!(view.dims(), &[2, 2, 3, 1]);
    assert_eq!(view.stride()?, &[18, 6, 1, 0]);
    assert_eq!(view.layout()?.start_offset(), 3);
    assert_eq!(
        view.to_vec::<i32>()?,
        [3, 4, 5, 9, 10, 11, 21, 22, 23, 27, 28, 29]
    );

    let selected = view
        .transpose(1, 2)?
        .slice(&[Index(-1), Ellipsis, Index(-2), Index(0)])?;
    assert!(selected.same_storage(&input));
    assert_eq!(selected.to_vec::<i32>()?, [21, 22, 23]);
    assert_eq!(selected.slice(&[Index(-1)])?.to_scalar::<i32>()?, 23);
    Ok(())
}

#[test]
fn reversed_axes_copy_only_the_selected_subset() -> Result<()> {
    let input = Tensor::arange(0i32, 24, &Device::Cpu)?.reshape([2, 3, 4])?;
    let view = input.slice(&[
        range(None, None, -1),
        Index(-2),
        NewAxis,
        Ellipsis,
        range(Some(-1), Some(-5), -2),
    ])?;
    assert_eq!(view.dims(), &[2, 1, 2]);
    assert_eq!(view.to_vec::<i32>()?, [19, 17, 7, 5]);
    assert!(!view.same_storage(&input));
    assert_eq!(view.storage_len(), 4);
    assert!(view.is_contiguous());
    Ok(())
}

#[test]
fn bounds_are_clipped_and_reverse_stop_distinguishes_omitted_from_minus_one() -> Result<()> {
    let input = Tensor::arange(0i32, 6, &Device::Cpu)?;
    for (slice, expected) in [
        (range(Some(isize::MIN), Some(isize::MAX), 2), vec![0, 2, 4]),
        (range(Some(-4), Some(-1), 2), vec![2, 4]),
        (range(Some(4), Some(1), 1), vec![]),
        (range(None, Some(-1), -1), vec![]),
        (range(Some(4), None, -3), vec![4, 1]),
        (range(Some(isize::MAX), Some(isize::MIN), -2), vec![5, 3, 1]),
        (range(None, None, isize::MIN), vec![5]),
    ] {
        let result = input.slice(&[slice])?;
        assert_eq!(result.to_vec::<i32>()?, expected);
    }
    Ok(())
}

#[test]
fn slices_handle_scalar_empty_and_large_broadcast_axes() -> Result<()> {
    let scalar = Tensor::full(7u8, (), &Device::Cpu)?;
    assert_eq!(scalar.slice(&[])?.to_scalar::<u8>()?, 7);
    assert_eq!(scalar.slice(&[NewAxis, Ellipsis, NewAxis])?.dims(), &[1, 1]);
    let huge = scalar.broadcast_as([usize::MAX])?;
    assert_eq!(huge.slice(&[Index(isize::MIN)])?.to_scalar::<u8>()?, 7);
    let tail = huge.slice(&[range(Some(-3), None, 2)])?;
    assert_eq!(tail.stride()?, &[0]);
    assert_eq!(tail.to_vec::<u8>()?, [7, 7]);
    let reversed = huge.slice(&[range(None, Some(-4), -1)])?;
    assert_eq!(reversed.to_vec::<u8>()?, [7, 7, 7]);

    let empty = Tensor::zeros((0, 2), DType::U8, &Device::Cpu)?;
    assert_eq!(
        empty.slice(&[range(None, None, -2), Index(0)])?.dims(),
        &[0]
    );
    assert!(empty.slice(&[Index(0)]).is_err());
    Ok(())
}

#[test]
fn invalid_selections_fail_before_access() -> Result<()> {
    let input = Tensor::zeros(2, DType::U8, &Device::Cpu)?;
    for indices in [
        &[Index(-3)][..],
        &[Index(2)],
        &[Ellipsis, Ellipsis],
        &[Index(0), Index(0)],
    ] {
        assert!(matches!(
            input.slice(indices),
            Err(Error::InvalidSlice { .. })
        ));
    }
    assert!(matches!(
        input.slice(&[range(None, None, 0)]),
        Err(Error::ZeroSliceStep)
    ));
    assert!(input.get(0)?.slice(&[Index(0)]).is_err());
    Ok(())
}
