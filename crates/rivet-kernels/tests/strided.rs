use rivet_kernels::buffer::{BufferMut, StridedBufferRef, StridedLayoutRef};

#[test]
fn copy_offset_broadcast_and_reject_wrong_shape_before_writing() {
    let layout = StridedLayoutRef::new(&[2, 3], &[0, 2], 1).unwrap();
    let view = StridedBufferRef::new(&[0, 1, 2, 3, 4, 5], layout).unwrap();
    let mut dst = [0; 6];
    assert!(
        view.copy_to(BufferMut::new(&mut dst, &[3, 2]).unwrap())
            .is_err()
    );
    assert_eq!(dst, [0; 6]);
    view.copy_to(BufferMut::new(&mut dst, &[2, 3]).unwrap())
        .unwrap();
    assert_eq!(dst, [1, 3, 5, 1, 3, 5]);
}

#[test]
fn validate_span_before_iteration() {
    assert!(StridedLayoutRef::new(&[1], &[], 0).is_err());
    for stride in [2, usize::MAX] {
        let strides = [stride];
        let layout = StridedLayoutRef::new(&[2], &strides, 1).unwrap();
        assert!(StridedBufferRef::new(&[1, 2, 3], layout).is_err());
    }
    let empty = StridedLayoutRef::new(&[0], &[1], usize::MAX).unwrap();
    StridedBufferRef::<u8>::new(&[], empty)
        .unwrap()
        .copy_to(BufferMut::new(&mut [], &[0]).unwrap())
        .unwrap();
}
