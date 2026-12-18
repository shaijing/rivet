use rivet_core::{DType, Device, Error, Result, Tensor};

#[test]
fn inferred_dimension_requires_an_unambiguous_integer_size() -> Result<()> {
    let x = Tensor::arange(0i32, 24, &Device::Cpu)?;
    assert_eq!(x.reshape_infer(&[2, -1, 4])?.dims(), &[2, 3, 4]);
    assert_eq!(x.view_infer(&[-1, 8])?.dims(), &[3, 8]);
    assert!(x.reshape_infer(&[2, 12])?.same_storage(&x));
    for shape in [[-1, -1], [-2, 12], [5, -1], [0, -1]] {
        assert!(matches!(
            x.reshape_infer(&shape),
            Err(Error::InvalidInferredShape { .. })
        ));
        assert!(matches!(
            x.view_infer(&shape),
            Err(Error::InvalidInferredShape { .. })
        ));
    }
    assert!(matches!(
        x.view_infer(&[5, 5]),
        Err(Error::InvalidReshape { .. })
    ));
    let max = usize::MAX as i128;
    assert!(matches!(
        x.reshape_infer(&[max, 2, -1]),
        Err(Error::ShapeElementCountOverflow)
    ));
    assert!(matches!(
        x.view_infer(&[max + 1]),
        Err(Error::ShapeElementCountOverflow)
    ));

    let scalar = x.get(0)?;
    assert_eq!(scalar.view_infer(&[-1])?.dims(), &[1]);
    assert_eq!(scalar.view_infer(&[])?.rank(), 0);
    Ok(())
}

#[test]
fn empty_views_preserve_storage_and_infer_only_with_nonzero_known_product() -> Result<()> {
    let x = Tensor::zeros((2, 3), DType::F32, &Device::Cpu)?;
    let empty = x.narrow(0, 2, 0)?.transpose(0, 1)?;
    assert!(!empty.is_contiguous());
    let view = empty.view_infer(&[2, -1, 3])?;
    assert!(view.same_storage(&x));
    assert_eq!(view.layout()?.start_offset(), 6);
    assert_eq!(view.dims(), &[2, 0, 3]);
    assert!(matches!(
        empty.reshape_infer(&[-1, 0]),
        Err(Error::InvalidInferredShape { .. })
    ));
    assert_eq!(
        empty.reshape_infer(&[usize::MAX as i128, 2, 0])?.dims(),
        &[usize::MAX, 2, 0]
    );
    Ok(())
}

#[test]
fn views_can_merge_and_split_runs_without_crossing_row_gaps() -> Result<()> {
    let x = Tensor::arange(0i32, 40, &Device::Cpu)?.reshape((2, 5, 4))?;
    let crop = x.narrow(1, 1, 3)?;
    assert_eq!(crop.reshape(crop.shape())?.layout()?, crop.layout()?);
    let merged = crop.view((2, 12))?;
    assert!(merged.same_storage(&x));
    assert_eq!(merged.stride()?, &[20, 1]);
    assert_eq!(merged.layout()?.start_offset(), 4);
    let split = merged.view_infer(&[1, 2, 1, -1, 2, 1])?;
    assert_eq!(split.dims(), &[1, 2, 1, 6, 2, 1]);
    assert_eq!(split.to_vec::<i32>()?, crop.to_vec::<i32>()?);
    assert_eq!(split.view((2, 3, 4))?.layout()?, crop.layout()?);
    assert!(matches!(crop.view((4, 6)), Err(Error::IncompatibleView)));

    let every_fourth = x.get_on_dim(2, 2)?;
    let strided = every_fourth.reshape((5, 2))?;
    assert!(strided.same_storage(&x));
    assert_eq!(strided.stride()?, &[8, 4]);
    assert_eq!(strided.to_vec::<i32>()?, every_fourth.to_vec::<i32>()?);
    Ok(())
}

#[test]
fn incompatible_transposes_broadcasts_and_windows_copy_in_logical_order() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?;
    let transposed = x.reshape((2, 3))?.t()?;
    let broadcast = x.broadcast_as((2, 6))?;
    let windows = x.unfold(0, 3, 1)?;
    for source in [transposed, broadcast, windows] {
        let expanded = source.unsqueeze(1)?;
        assert!(expanded.view(source.shape())?.same_storage(&x));
        assert!(matches!(
            source.view_infer(&[-1]),
            Err(Error::IncompatibleView)
        ));
        let flat = source.reshape_infer(&[-1])?;
        assert!(flat.is_contiguous());
        assert!(!flat.same_storage(&x));
        assert_eq!(flat.to_vec::<i32>()?, source.to_vec::<i32>()?);
    }
    let repeated = x.get(3)?.broadcast_as((2, 3))?.view(6)?;
    assert_eq!(repeated.stride()?, &[0]);
    assert_eq!(repeated.to_vec::<i32>()?, [3; 6]);
    assert!(x.unfold(0, 3, 3)?.view(6)?.same_storage(&x));
    Ok(())
}
