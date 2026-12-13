use rivet_core::{DType, Device, Error, PadMode, Result, Tensor};

#[test]
fn mask_fill_broadcasts_both_inputs_and_keeps_integer_precision() -> Result<()> {
    let x = Tensor::from_slice(&[1i64, 2, 3, 4], [2, 2], &Device::Cpu)?.t()?;
    let mask = Tensor::from_slice(&[0u8, 2, 1, 0], [2, 2, 1], &Device::Cpu)?;
    let v = i64::MAX;
    let output = x.mask_fill(&mask, v)?;
    assert_eq!(output.dims(), [2, 2, 2]);
    assert_eq!(output.to_vec::<i64>()?, [1, 3, v, v, v, v, 2, 4]);
    assert!(output.is_contiguous() && !output.same_storage(&x));
    assert_eq!(x.to_vec::<i64>()?, [1, 3, 2, 4]);
    assert!(matches!(
        x.mask_fill(&x, v),
        Err(Error::UnexpectedDType {
            expected: DType::U8,
            ..
        })
    ));
    assert!(matches!(
        x.mask_fill(&mask, 1i32),
        Err(Error::UnexpectedDType { .. })
    ));
    let wrong = Tensor::zeros(3, DType::U8, &Device::Cpu)?;
    assert!(matches!(
        x.mask_fill(&wrong, v),
        Err(Error::InvalidBroadcast { .. })
    ));
    let empty = Tensor::zeros([0, 1, 1], DType::U8, &Device::Cpu)?;
    assert_eq!(x.mask_fill(&empty, v)?.dims(), [0, 2, 2]);
    Ok(())
}

#[test]
fn padding_handles_crops_broadcasts_and_trailing_axes() -> Result<()> {
    let x = Tensor::arange(0i32, 12, &Device::Cpu)?
        .reshape([3, 4])?
        .narrow(1, 1, 2)?
        .t()?;
    let y = x.pad(&[(1, 1), (2, 1)], PadMode::Reflect)?;
    assert_eq!(y.dims(), [4, 6]);
    assert_eq!(
        y.to_vec::<i32>()?,
        [
            10, 6, 2, 6, 10, 6, 9, 5, 1, 5, 9, 5, 10, 6, 2, 6, 10, 6, 9, 5, 1, 5, 9, 5,
        ]
    );
    assert!(y.is_contiguous() && !y.same_storage(&x));
    let repeated = x.get(0)?.broadcast_as([2, 3])?;
    assert_eq!(
        repeated.pad_constant(&[(1, 2)], -3)?.to_vec::<i32>()?,
        [-3, 1, 5, 9, -3, -3, -3, 1, 5, 9, -3, -3]
    );
    assert_eq!(x.pad(&[(0, 0)], PadMode::Zero)?.id(), x.id());
    assert_eq!(x.pad_constant(&[], 0i32)?.id(), x.id());
    assert_eq!(
        x.pad(&[(1, 1), (0, 0)], PadMode::Edge)?.to_vec::<i32>()?,
        [1, 5, 9, 1, 5, 9, 2, 6, 10, 2, 6, 10]
    );
    Ok(())
}

#[test]
fn empty_dimensions_and_padding_limits_are_checked_before_allocating() -> Result<()> {
    let x = Tensor::zeros([2, 0], DType::U8, &Device::Cpu)?;
    assert_eq!(x.pad_constant(&[(1, 2)], 7u8)?.to_vec::<u8>()?, [7; 6]);
    assert_eq!(x.pad(&[(1, 1), (0, 0)], PadMode::Reflect)?.dims(), [4, 0]);
    for mode in [PadMode::Reflect, PadMode::Edge] {
        assert!(matches!(
            x.pad(&[(0, 1)], mode),
            Err(Error::InvalidPadding { dim: 1, .. })
        ));
    }
    let x = Tensor::ones([1, 3], DType::U8, &Device::Cpu)?;
    for padding in [[(0, 0), (3, 0)], [(1, 0), (0, 0)], [(0, 0), (0, 3)]] {
        assert!(matches!(
            x.pad(&padding, PadMode::Reflect),
            Err(Error::InvalidPadding { .. })
        ));
    }
    assert!(matches!(
        x.pad(&[(0, 0); 3], PadMode::Zero),
        Err(Error::InvalidPaddingRank { .. })
    ));
    assert!(matches!(
        x.pad_constant(&[(1, 1)], 0i32),
        Err(Error::UnexpectedDType { .. })
    ));
    for bad in [
        x.pad_with_zeros(1, usize::MAX, 0),
        x.pad_with_same(0, 0, usize::MAX),
        x.pad_constant(&[(usize::MAX, 1)], 3u8),
    ] {
        assert!(matches!(bad, Err(Error::ShapeElementCountOverflow)));
    }
    let scalar = Tensor::full(1u8, (), &Device::Cpu)?;
    assert!(scalar.pad(&[], PadMode::Reflect)?.same_storage(&scalar));
    assert!(scalar.pad(&[(0, 0)], PadMode::Zero).is_err());
    Ok(())
}
