use crate::tensor::ops::element::extreme_slice;
use std::arch::x86_64::{
    __m256, _CMP_UNORD_Q, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps,
    _mm256_movemask_ps, _mm256_set1_ps, _mm256_storeu_ps,
};

pub(super) fn f32_extreme(first: f32, rest: &[f32], use_min: bool) -> f32 {
    if rest.len() >= 63 && std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: AVX was detected and the input is a valid shared slice.
        unsafe {
            if use_min {
                avx_extreme::<true>(first, rest)
            } else {
                avx_extreme::<false>(first, rest)
            }
        }
    } else {
        extreme_slice(first, rest, use_min)
    }
}

#[target_feature(enable = "avx")]
unsafe fn avx_extreme<const MIN: bool>(first: f32, rest: &[f32]) -> f32 {
    if first.is_nan() {
        return first;
    }

    let (vectors, tail) = rest.as_chunks::<8>();
    let mut best: __m256 = _mm256_set1_ps(first);
    for vector in vectors {
        // SAFETY: the array contains eight readable elements. Alignment is optional.
        let values = unsafe { _mm256_loadu_ps(vector.as_ptr()) };
        let nan_mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(values, values));
        if nan_mask != 0 {
            return vector[nan_mask.trailing_zeros() as usize];
        }
        best = if MIN {
            _mm256_min_ps(best, values)
        } else {
            _mm256_max_ps(best, values)
        };
    }

    let mut lanes = [0.0; 8];
    // SAFETY: the destination contains eight writable elements.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), best) };
    let result = extreme_slice(extreme_slice(first, &lanes, MIN), tail, MIN);

    // The scalar reduction retains the first zero on ties, including its sign.
    if result == 0.0 {
        if first == 0.0 {
            first
        } else {
            rest.iter()
                .copied()
                .find(|&value| value == 0.0)
                .unwrap_or(result)
        }
    } else {
        result
    }
}
