use half::{bf16, f16};

use rivet_host::{BufferMut, BufferRef, BufferView, BufferViewMut, DType, Error, Result};

#[test]
fn dense_borrows_cover_all_scalar_types() -> Result<()> {
    macro_rules! check {
        ($ty:ty,$kind:ident) => {{
            let source = [<$ty>::default(); 6];
            let input = BufferRef::<$ty>::from_storage(BufferView::new::<$ty>(&source), &[2, 3])?;
            assert_eq!(input.as_slice().as_ptr(), source.as_ptr());
            assert_eq!(input.dtype(), DType::$kind);
            assert_eq!(input.nbytes(), std::mem::size_of_val(&source));
            assert_eq!(input.rank(), 2);
            let mut dst = [<$ty>::default(); 6];
            let address = dst.as_ptr();
            let mut output =
                BufferMut::<$ty>::from_storage(BufferViewMut::new::<$ty>(&mut dst), &[2, 3])?;
            output.copy_from(input)?;
            assert_eq!(output.as_ref().shape(), input.shape());
            assert_eq!(output.into_mut_slice().as_ptr(), address);
        }};
    }
    rivet_host::for_each_dtype!(check);
    Ok(())
}

#[test]
fn scalar_empty_and_overflow_are_distinct() -> Result<()> {
    let scalar = BufferRef::new(&[7i64], &[])?;
    assert_eq!((scalar.rank(), scalar.len()), (0, 1));
    assert!(BufferRef::<u8>::new(&[], &[usize::MAX, 2, 0])?.is_empty());
    assert!(matches!(
        BufferRef::<u8>::new(&[], &[usize::MAX, 2]),
        Err(Error::ShapeElementCountOverflow)
    ));
    assert!(matches!(
        BufferRef::<f32>::new(&[], &[]),
        Err(Error::BufferLength { .. })
    ));
    Ok(())
}

#[test]
fn copy_checks_shape_and_type_before_mutating() -> Result<()> {
    let mut dst = [0u32; 4];
    assert!(BufferMut::<f32>::from_storage(BufferViewMut::new::<u32>(&mut dst), &[4]).is_err());
    assert!(BufferRef::<f32>::from_storage(BufferView::new::<u32>(&dst), &[4]).is_err());
    let mut view = BufferMut::new(&mut dst, &[2, 2])?;
    let src = [1, 2, 3, 4];
    assert!(view.copy_from(BufferRef::new(&src, &[4])?).is_err());
    assert_eq!(view.as_slice(), [0; 4]);
    view.copy_from(BufferRef::new(&src, &[2, 2])?)?;
    view.as_mut_slice()[1] = 7;
    assert_eq!(dst, [1, 7, 3, 4]);
    Ok(())
}
