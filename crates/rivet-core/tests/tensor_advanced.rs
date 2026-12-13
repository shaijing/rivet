use rivet_core::{
    AdvancedIndex::{Basic, Tensor as Array},
    DType, Device, Error, Result, Tensor,
    TensorIndex::{Ellipsis, Index, NewAxis, Slice},
};
const CPU: Device = Device::Cpu;

#[test]
fn splitting_reordering_and_iterating_are_views() -> Result<()> {
    let x = Tensor::arange(0i32, 30, &CPU)?
        .reshape([2, 3, 5])?
        .transpose(0, 1)?;
    let parts = x.split(2, 2)?;
    assert_eq!(
        parts.iter().map(|p| p.dims()[2]).collect::<Vec<_>>(),
        [2, 2, 1]
    );
    assert!(parts.iter().all(|p| p.same_storage(&x)));
    let parts = x.split_with_sizes(&[0, 2, 0, 3], 2)?;
    assert_eq!(parts[2].elem_count(), 0);
    assert_eq!(
        Tensor::cat(&parts.iter().collect::<Vec<_>>(), 2)?.to_vec::<i32>()?,
        x.to_vec::<i32>()?
    );
    assert!(x.split(0, 1).is_err());
    assert!(x.split_with_sizes(&[usize::MAX, 1], 0).is_err());
    assert!(x.narrow(0, 0, 0)?.split(1, 0)?.is_empty());
    let moved = x.movedims(&[0, -1], &[-1, 1])?;
    assert_eq!(moved.layout(), x.permute(&[1, 2, 0])?.layout());
    assert!(moved.same_storage(&x));
    assert_eq!(x.movedim(0, -1)?.layout(), moved.layout());
    assert_eq!(x.swap_dims(0, 1)?.dims(), [2, 3, 5]);
    assert!(x.movedims(&[1, 1], &[0, 2]).is_err());
    let expanded = x.unsqueeze_dims(&[-1, 1, 0])?;
    assert_eq!(expanded.dims(), [1, 1, 3, 2, 5, 1]);
    assert_eq!(expanded.squeeze_dims(&[0, 1, -1, 2])?.layout(), x.layout());
    assert!(x.unsqueeze_dims(&[0, -5]).is_err());
    let mut rows = x.iter_dim(0)?;
    assert_eq!(rows.len(), 3);
    let row = rows.next().unwrap()?;
    assert_eq!(row.dims(), [1, 2, 5]);
    assert!(row.same_storage(&x));
    assert_eq!(rows.len(), 2);
    Ok(())
}

#[test]
fn tiled_and_interleaved_repetition_and_roll_are_distinct() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &CPU)?.reshape([2, 3])?;
    assert_eq!(
        x.repeat_dim(1, 2)?.to_vec::<i32>()?,
        [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5]
    );
    assert_eq!(
        x.repeat_interleave(2, 1)?.to_vec::<i32>()?,
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    );
    let counts = Tensor::from_slice(&[0i32, 2, 1], 3, &CPU)?;
    assert_eq!(
        x.repeat_interleave_counts(&counts, 1)?.to_vec::<i32>()?,
        [1, 1, 2, 4, 4, 5]
    );
    assert!(x.repeat_interleave_counts(&counts.neg()?, 1).is_err());
    assert_eq!(x.repeat_interleave(0, 0)?.dims(), [0, 3]);
    assert!(x.repeat_interleave(usize::MAX, 0).is_err());
    assert_eq!(
        x.roll_dims(&[-1, 2], &[0, -1])?.to_vec::<i32>()?,
        [4, 5, 3, 1, 2, 0]
    );
    assert!(x.roll_dims(&[0, 1], &[0, -2]).is_err());
    let view = x.t()?.narrow(0, 1, 2)?.broadcast_left([3])?;
    for a in [i32::MIN, -1, 0, 1, 2, i32::MAX] {
        for b in [-3, 0, 1, 4] {
            assert_eq!(
                view.roll_dims(&[a, b, 1], &[1, 2, 0])?.to_vec::<i32>()?,
                view.roll(a, 1)?.roll(b, 2)?.roll(1, 0)?.to_vec::<i32>()?
            );
        }
    }
    Ok(())
}

#[test]
fn slice_updates_use_the_compact_destination_layout_and_borrow_original_data() -> Result<()> {
    let x = Tensor::arange(0i32, 12, &CPU)?.reshape([3, 4])?.t()?;
    let old = x.to_vec::<i32>()?;
    let reverse = Slice {
        start: None,
        stop: None,
        step: -1,
    };
    let y = x.slice_assign(&[reverse, Ellipsis], &x)?;
    assert_eq!(y.to_vec::<i32>()?, [3, 7, 11, 2, 6, 10, 1, 5, 9, 0, 4, 8]);
    assert_eq!(x.to_vec::<i32>()?, old);
    assert!(y.is_contiguous() && !x.same_storage(&y));
    let z = x.slice_assign(
        &[
            Slice {
                start: Some(-1),
                stop: None,
                step: -2,
            },
            NewAxis,
            Ellipsis,
        ],
        &x.get(0)?,
    )?;
    assert_eq!(z.to_vec::<i32>()?, [0, 4, 8, 0, 4, 8, 2, 6, 10, 0, 4, 8]);
    let empty = Slice {
        start: Some(3),
        stop: Some(1),
        step: 1,
    };
    assert_eq!(x.slice_fill(&[empty], 9i32)?.to_vec::<i32>()?, old);
    assert!(x.slice_fill(&[Index(0)], 3u8).is_err());
    assert!(x.slice_assign(&[Index(0)], &x).is_err());
    let alias = x.get(0)?.broadcast_as([2, 3])?;
    assert_eq!(
        alias.slice_fill(&[Index(-1)], -1i32)?.to_vec::<i32>()?,
        [0, 4, 8, -1, -1, -1]
    );
    Ok(())
}

#[test]
fn multidimensional_indices_handle_duplicates_zero_depth_and_empty_groups() -> Result<()> {
    let x = Tensor::arange(0i32, 12, &CPU)?
        .reshape([3, 2, 2])?
        .transpose(0, 1)?;
    let ids = Tensor::from_slice(&[0i16, 1, 0, 1, 2, 1], [2, 3], &CPU)?.t()?;
    let gathered = x.gather_nd(&ids)?;
    assert_eq!(gathered.dims(), [3, 2]);
    assert_eq!(gathered.to_vec::<i32>()?, [4, 5, 10, 11, 4, 5]);
    let updates = Tensor::from_slice(&[5i32, 3, 6], [3, 1], &CPU)?;
    let assigned = x.scatter_nd(&ids, &updates, false)?;
    let added = x.scatter_nd(&ids, &updates, true)?;
    assert_eq!(
        assigned.gather_nd(&ids)?.to_vec::<i32>()?,
        [6, 6, 3, 3, 6, 6]
    );
    assert_eq!(
        added.gather_nd(&ids)?.to_vec::<i32>()?,
        [15, 16, 13, 14, 15, 16]
    );
    let indices = Tensor::from_slice(&[1u8, 0, 1], 3, &CPU)?;
    let selected = x.select_assign(&indices, &updates, 1)?;
    assert_eq!(selected.get(1)?.to_vec::<i32>()?, [3, 3, 6, 6, 10, 11]);
    assert_eq!(x.take(&ids, 1)?.dims(), [2, 3, 2, 2]);
    let all = Tensor::zeros([2, 0], DType::I32, &CPU)?;
    assert_eq!(x.gather_nd(&all)?.dims(), [2, 2, 3, 2]);
    assert_eq!(
        x.gather_nd(&all)?.get(1)?.to_vec::<i32>()?,
        x.to_vec::<i32>()?
    );
    let empty = Tensor::zeros([0, 2], DType::I32, &CPU)?;
    assert_eq!(x.gather_nd(&empty)?.dims(), [0, 2]);
    assert!(matches!(
        x.gather_nd(&Tensor::full(-1i32, 1, &CPU)?),
        Err(Error::NegativeIndex { .. })
    ));
    assert!(x.gather_nd(&Tensor::full(2i32, 1, &CPU)?).is_err());
    assert!(x.gather_nd(&Tensor::ones(4, DType::I64, &CPU)?).is_err());
    assert!(x.gather_nd(&Tensor::ones(1, DType::F32, &CPU)?).is_err());
    Ok(())
}

#[test]
fn integer_arrays_broadcast_and_preserve_numpy_axis_order() -> Result<()> {
    let x = Tensor::arange(0i32, 24, &CPU)?.reshape([2, 3, 4])?;
    let i = Tensor::from_slice(&[-1i64, 0], [2, 1], &CPU)?;
    let j = Tensor::from_slice(&[2i32, 0, 3], 3, &CPU)?;
    let reverse = Basic(Slice {
        start: None,
        stop: None,
        step: -1,
    });
    let y = x.advanced_index(&[Array(&i), reverse, Array(&j)])?;
    assert_eq!(y.dims(), [2, 3, 3]);
    assert_eq!(
        y.get(0)?.to_vec::<i32>()?,
        [22, 18, 14, 20, 16, 12, 23, 19, 15]
    );
    assert!(!y.same_storage(&x));
    let z = x.advanced_index(&[reverse, Array(&i), Array(&j)])?;
    assert_eq!(z.dims(), [2, 2, 3]);
    assert_eq!(z.get(0)?.to_vec::<i32>()?, [22, 20, 23, 14, 12, 15]);
    let mask = x.gt_scalar(20i32)?;
    assert_eq!(
        x.advanced_index(&[Array(&mask)])?.to_vec::<i32>()?,
        [21, 22, 23]
    );
    assert_eq!(
        x.advanced_index(&[Array(&mask), Basic(Ellipsis)])?
            .to_vec::<i32>()?,
        [21, 22, 23]
    );
    let bad_mask = Tensor::ones(4, DType::U8, &CPU)?;
    assert!(
        x.advanced_index(&[Array(&bad_mask), Basic(Ellipsis)])
            .is_err()
    );
    Ok(())
}
