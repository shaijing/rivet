mod cse_execution;
mod optimization;
mod pipeline;
mod semantic_rewrite;

/// XLA may contract a multiply-add or multiply by a rounded reciprocal.
#[track_caller]
pub(crate) fn assert_f32_close(actual: impl AsRef<[f32]>, expected: impl AsRef<[f32]>) {
    let (actual, expected) = (actual.as_ref(), expected.as_ref());
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a == b || (a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-6 + 1e-6 * b.abs()),
            "pixel {i}: got {a}, expected {b}"
        );
    }
}
