use half::{bf16, f16};

use rivet_core::{BufferMut, BufferRef, DType, Device, Result, Tensor};
use rivet_kernels::buffer::Error;

#[test]
fn dense_borrows_cover_all_scalar_types() -> Result<()> {
    macro_rules! check {
        ($ty:ty,$kind:ident) => {{
            let source = [<$ty>::default(); 6];
            let tensor = Tensor::from_slice(&source, (2, 3), &Device::Cpu)?;
            let input = BufferRef::new(tensor.cpu_slice::<$ty>()?, &[2, 3])?;
            assert_eq!(
                input.as_slice().as_ptr().cast::<u8>(),
                tensor.storage_base_ptr()
            );
            assert_eq!(tensor.dtype(), DType::$kind);
            assert_eq!(input.nbytes(), std::mem::size_of_val(&source));
            assert_eq!(input.rank(), 2);
            let mut dst = [<$ty>::default(); 6];
            let address = dst.as_ptr();
            let mut output = BufferMut::new(&mut dst, &[2, 3])?;
            output.copy_from(input)?;
            assert_eq!(output.as_ref().shape(), input.shape());
            assert_eq!(output.into_mut_slice().as_ptr(), address);
        }};
    }
    rivet_core::for_each_dtype!(check);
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
    let tensor = Tensor::from_slice(&dst, 4, &Device::Cpu)?;
    assert!(matches!(
        tensor.cpu_slice::<f32>(),
        Err(rivet_core::Error::UnexpectedDType {
            expected: DType::F32,
            actual: DType::U32
        })
    ));
    let mut view = BufferMut::new(&mut dst, &[2, 2])?;
    let src = [1, 2, 3, 4];
    assert!(view.copy_from(BufferRef::new(&src, &[4])?).is_err());
    assert_eq!(view.as_slice(), [0; 4]);
    view.copy_from(BufferRef::new(&src, &[2, 2])?)?;
    view.as_mut_slice()[1] = 7;
    assert_eq!(dst, [1, 7, 3, 4]);
    Ok(())
}

#[test]
fn cpu_slice_borrows_physical_data_and_preserves_the_layout() -> Result<()> {
    let base = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6], (2, 3), &Device::Cpu)?;
    let view = base.narrow(1, 1, 2)?.transpose(0, 1)?;
    view.with_cpu_slice::<i32, _>(|values, layout| {
        assert_eq!(values.as_ptr(), base.cpu_slice::<i32>()?.as_ptr());
        assert_eq!(values, &[1, 2, 3, 4, 5, 6]);
        assert_eq!(layout.start_offset(), 1);
        assert_eq!(
            layout
                .strided_index()
                .map(|i| values[i])
                .collect::<Vec<_>>(),
            [2, 5, 3, 6]
        );
        Ok(())
    })?;
    let empty = Tensor::from_slice::<f64, _>(&[], 0, &Device::Cpu)?;
    assert!(empty.cpu_slice::<f64>()?.is_empty());
    assert!(empty.cpu_slice::<u8>().is_err());
    Ok(())
}
