use rivet_kernels::{
    ReduceElement, arithmetic, contraction, mask,
    ordering::{self, Selection},
    stats,
};

#[test]
fn compact_covers_unaligned_vectors_mixed_masks_and_tail() {
    for n in [0, 1, 31, 32, 63, 64, 65, 128, 257] {
        let values = (0..n).collect::<Vec<_>>();
        let mut flags = vec![0; n + 1];
        for (i, v) in flags.iter_mut().enumerate() {
            *v = match i / 32 % 3 {
                0 => 0,
                1 => 255,
                _ => (i % 3) as u8,
            }
        }
        let flags = &flags[1..];
        let expected = values
            .iter()
            .copied()
            .zip(flags)
            .filter_map(|(i, &m)| (m != 0).then_some(i))
            .collect::<Vec<_>>();
        let mut out = vec![0; expected.len()];
        assert!(mask::compact(&values, flags, &mut out));
        assert_eq!(out, expected);
        out.push(0);
        assert!(!mask::compact(&values, flags, &mut out));
        if !expected.is_empty() {
            assert!(!mask::compact(
                &values,
                flags,
                &mut out[..expected.len() - 1]
            ))
        }
    }
}

#[test]
fn grouped_statistics_and_extremes() {
    let x = [i64::MAX - 2, i64::MIN, i64::MAX, i64::MIN + 2];
    let mut y = [0; 2];
    let mut means = [0; 2];
    stats::reduce(
        &x,
        &[2, 2],
        &[0],
        Some((1, false)),
        &mut y,
        Some(&mut means),
    );
    assert_eq!(y, [2, 2]);
    assert_eq!(means, [i64::MAX - 1, i64::MIN + 1]);
    let mut row = [1f32; 129];
    row[100] = -0.;
    row[111] = 0.;
    assert_eq!(
        f32::contiguous_extreme(1., &row, true).to_bits(),
        (-0f32).to_bits()
    );
    row[65] = f32::NAN;
    assert!(f32::contiguous_extreme(1., &row, true).is_nan());
}

#[test]
fn stable_top_k_reuses_positions() {
    let x = (0..2048).map(|n| n % 13).collect::<Vec<_>>();
    let mut scratch = rivet_kernels::Workspace::new();
    let mut indices = [0; 8];
    for _ in 0..2 {
        ordering::select(
            &x,
            2048,
            1,
            Selection::Prefix {
                k: 8,
                descending: true,
                sorted: true,
            },
            None,
            Some(&mut indices),
            &mut scratch,
        );
        assert_eq!(indices, [12, 25, 38, 51, 64, 77, 90, 103]);
    }
    assert_eq!(scratch.len(), 8);
}

#[test]
fn large_map_matches_wrapping_scalar_and_preserves_tail() {
    let input = vec![i32::MAX; 262145];
    let mut out = vec![0; input.len()];
    arithmetic::affine(&input, 3, 7, &mut out);
    assert!(
        out.iter()
            .all(|&v| v == i32::MAX.wrapping_mul(3).wrapping_add(7))
    );
    assert_eq!(arithmetic::powi(2i64, 63), Some(i64::MIN));
    assert_eq!(arithmetic::powi(2i32, -1), None);
}

#[test]
fn contraction_strides_include_diagonal_and_broadcast() {
    let mut out = [0.; 2];
    contraction::einsum(
        &[&[1., 2., 3., 4.], &[2., 3.]],
        &[2, 2],
        &[vec![0, 3], vec![1, 0]],
        &mut out,
    );
    assert_eq!(out, [10., 15.])
}

#[cfg(feature = "rivet-blas-sys")]
#[test]
fn lapack_checks_lengths_before_native_calls() {
    use rivet_kernels::lapack::Factor;
    assert!(f64::solve(2, 1, &mut [0.; 3], &mut [0.; 2]).is_err());
    assert!(f64::syev(2, &mut [0.; 4], &mut [0.; 1]).is_err());
    let mut rhs = [6., 12.];
    f64::solve(2, 1, &mut [2., 0., 0., 4.], &mut rhs).unwrap();
    assert_eq!(rhs, [3., 3.]);
}

#[test]
fn histogram_resets_output_and_includes_right_endpoint() {
    use rivet_kernels::counts::accumulate;
    let mut out = [99.0; 2];
    accumulate(
        &[-1., 0., 1., 2., 3., f64::NAN],
        Some(&[0., 1., 2.]),
        Some(&[1., 2., 3., 4., 5., 6.]),
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [2., 7.]);
    let mut counts = [99i64; 2];
    accumulate(&[0i32, 1, 0], None, None, &mut counts).unwrap();
    assert_eq!(counts, [2, 1]);
    assert!(accumulate(&[-1i32], None, None, &mut counts).is_err());
}

#[test]
fn padding_handles_contiguous_sequences_and_padded_inner_axes() {
    use rivet_kernels::sequence::{lengths_to_mask, pad};
    let mut out = [9; 12];
    pad(&[1, 2, 3, 4], &[2, 2], &[3, 4], 0, false, &mut out);
    assert_eq!(out, [1, 2, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0]);
    pad(&[1, 2, 3, 4], &[2, 2], &[6, 2], 0, true, &mut out);
    assert_eq!(out, [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4]);
    lengths_to_mask(&[0i64, 2, 4], 4, true, &mut out).unwrap();
    assert_eq!(out, [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
}

#[test]
fn sampling_reuses_workspace_and_checks_weights_before_drawing() {
    use rivet_kernels::sampling::sample_row;
    let mut work = rivet_kernels::Workspace::new();
    let mut out = [0; 2];
    sample_row(&[0., 2., 0.], true, |_| 0.5, &mut work, &mut out).unwrap();
    assert_eq!(out, [1, 1]);
    sample_row(&[3., 0., 2.], false, |_| 0.5, &mut work, &mut out).unwrap();
    assert_eq!(out, [0, 2]);
    assert!(sample_row(&[0., 1.], false, |_| panic!(), &mut work, &mut out).is_err());
}

#[test]
fn workspace_reuses_capacity_across_lanes_and_calls() {
    let mut work = rivet_kernels::Workspace::filled(16, usize::MAX).unwrap();
    let capacity = work.capacity();
    let mut out = [0.; 2];
    for _ in 0..2 {
        rivet_kernels::ordering::quantiles(&[1, 3, 4, 7, 2, 2], 3, 1, 0.5, &mut out, &mut work);
        assert_eq!(out, [3., 2.]);
        assert_eq!(work.reset(4, 0).unwrap(), &[0; 4]);
        assert_eq!(work.capacity(), capacity);
    }
}

#[cfg(feature = "rivet-blas-sys")]
#[test]
fn matmul_strided_input_and_shape_preflight() {
    use rivet_kernels::buffer::{BufferMut, StridedBufferRef, StridedLayoutRef};
    use rivet_kernels::linalg::Blas;
    let a = StridedBufferRef::new(
        &[0., 1., 2., 3., 4.],
        StridedLayoutRef::new(&[2, 2], &[1, 2], 1).unwrap(),
    )
    .unwrap();
    let mut out = [0f32; 4];
    assert!(f32::matmul_into(BufferMut::new(&mut out, &[4]).unwrap(), a, a, 1., 0.).is_err());
    assert_eq!(out, [0.; 4]);
    f32::matmul_into(BufferMut::new(&mut out, &[2, 2]).unwrap(), a, a, 1., 0.).unwrap();
    assert_eq!(out, [7., 15., 10., 22.]);
}

#[cfg(feature = "rivet-blas-sys")]
#[test]
fn wide_qr_uses_reusable_work_without_mutating_input() {
    use rivet_kernels::buffer::BufferRef;
    use rivet_kernels::{Workspace, lapack::Factors};
    let input = [1f64, 0., 3., 0., 1., 4.];
    let mut work = Workspace::filled(12, f64::NAN).unwrap();
    let capacity = work.capacity();
    let mut q = [0.; 4];
    let mut r = [0.; 6];
    for _ in 0..2 {
        Factors::Qr {
            q: &mut q,
            r: &mut r,
        }
        .compute(BufferRef::new(&input, &[2, 3]).unwrap(), &mut work)
        .unwrap();
        assert_eq!(work.capacity(), capacity);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(q[2 * i] * r[j] + q[2 * i + 1] * r[j + 3], input[3 * i + j]);
            }
        }
    }
    assert_eq!(input, [1., 0., 3., 0., 1., 4.]);
}
