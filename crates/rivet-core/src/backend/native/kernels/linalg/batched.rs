//! Allocation-free traversal of matrix batches. This uses the linked BLAS
//! provider's ordinary GEMM/GEMV entry points, so it also works through
//! FlexiBLAS and does not require vendor-specific batch symbols.
use super::*;
use rayon::prelude::*;

pub(crate) struct StridedBatch<'a, T> {
    pub(super) lhs: Input<'a, T>,
    pub(super) rhs: Input<'a, T>,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) count: usize,
    batch_rank: usize,
    lhs_step: Option<usize>,
    rhs_step: Option<usize>,
    output_step: usize,
}

/// Flatten only batches whose logical iteration has one constant increment.
/// Singleton dimensions do not constrain the stride; fully broadcast inputs
/// have increment zero. Irregular batches use per-matrix offsets.
fn batch_step(dims: &[usize], strides: &[usize]) -> Option<usize> {
    let mut step = None;
    let mut span = 0usize;
    for (&dim, &stride) in dims.iter().zip(strides).rev() {
        if dim <= 1 {
            continue;
        }
        if step.is_some() && stride != span {
            return None;
        }
        step.get_or_insert(stride);
        span = stride.checked_mul(dim)?;
    }
    Some(step.unwrap_or(0))
}

impl<'a, T: LinearFloat> StridedBatch<'a, T> {
    /// The caller validated matching batch/inner dimensions, full storage
    /// spans, non-empty matrices, and the exact output length.
    pub(super) fn new(
        lhs: Input<'a, T>,
        rhs: Input<'a, T>,
        count: usize,
        reduce: bool,
    ) -> Option<Self> {
        let rank = lhs.layout.dims().len();
        let batch_dims = &lhs.layout.dims()[..rank - 2];
        let (m, k, n) = (
            lhs.layout.dims()[rank - 2],
            lhs.layout.dims()[rank - 1],
            rhs.layout.dims()[rank - 1],
        );
        // Fold each trailing batch axis that shares the RHS and advances
        // the LHS by one matrix. Earlier axes can still vary independently.
        // Reductions need to keep their original accumulation order.
        let mut batch_rank = batch_dims.len();
        let mut rows = m;
        let mut products = count;
        if !reduce {
            while batch_rank > 0 {
                let axis = batch_rank - 1;
                let dim = batch_dims[axis];
                if dim > 1 {
                    if rhs.layout.stride()[axis] != 0
                        || rows.checked_mul(lhs.layout.stride()[rank - 2])
                            != Some(lhs.layout.stride()[axis])
                    {
                        break;
                    }
                    rows = rows.checked_mul(dim)?;
                    products /= dim;
                }
                batch_rank -= 1;
            }
        }
        let step =
            |layout: &Layout| batch_step(&batch_dims[..batch_rank], &layout.stride()[..batch_rank]);
        let lhs_step = step(lhs.layout);
        let rhs_step = step(rhs.layout);
        if reduce && (lhs_step.is_none() || rhs_step.is_none()) {
            return None;
        }
        Some(Self {
            lhs,
            rhs,
            m: rows,
            n,
            k,
            count: products,
            batch_rank,
            lhs_step,
            rhs_step,
            output_step: if reduce { 0 } else { rows.checked_mul(n)? },
        })
    }

    // The product index ranges over the unmerged prefix. Decode it only
    // for irregular layouts, once per matrix rather than per element.
    fn offset(&self, layout: &Layout, mut index: usize, step: Option<usize>) -> usize {
        let mut offset = layout.start_offset();
        if let Some(step) = step {
            return offset + index * step;
        }
        for axis in (0..self.batch_rank).rev() {
            let dim = layout.dims()[axis];
            offset += (index % dim) * layout.stride()[axis];
            index /= dim;
        }
        offset
    }

    pub(super) fn lhs_offset(&self, index: usize) -> usize {
        self.offset(self.lhs.layout, index, self.lhs_step)
    }

    pub(super) fn rhs_offset(&self, index: usize) -> usize {
        self.offset(self.rhs.layout, index, self.rhs_step)
    }

    pub(super) fn output_offset(&self, index: usize) -> usize {
        index * self.output_step
    }

    pub(super) fn beta(&self, index: usize, beta: T) -> T {
        if self.output_step == 0 && index != 0 {
            T::from_f64(1.0)
        } else {
            beta
        }
    }

    /// The destination may be uninitialized if beta is zero. For all other
    /// cases the whole output must be initialized and uniquely writable.
    pub(super) unsafe fn gemm(&self, output: *mut T, alpha: T, beta: T) -> bool {
        let rank = self.lhs.layout.dims().len();
        let (Ok(a_rs), Ok(a_cs), Ok(b_rs), Ok(b_cs), Ok(c_rs)) = (
            isize::try_from(self.lhs.layout.stride()[rank - 2]),
            isize::try_from(self.lhs.layout.stride()[rank - 1]),
            isize::try_from(self.rhs.layout.stride()[rank - 2]),
            isize::try_from(self.rhs.layout.stride()[rank - 1]),
            isize::try_from(self.n),
        ) else {
            return false;
        };
        let compute = |index, dst, parallelism| {
            let beta = self.beta(index, beta);
            // SAFETY: complete input spans were validated before constructing
            // this descriptor. Offsets preserve logical batch order and each
            // caller holds the exclusive destination for that product.
            unsafe {
                gemm::gemm(
                    self.m,
                    self.n,
                    self.k,
                    dst,
                    1,
                    c_rs,
                    beta != T::from_f64(0.0),
                    self.lhs.values.as_ptr().add(self.lhs_offset(index)),
                    a_cs,
                    a_rs,
                    self.rhs.values.as_ptr().add(self.rhs_offset(index)),
                    b_cs,
                    b_rs,
                    beta,
                    alpha,
                    false,
                    false,
                    false,
                    parallelism,
                );
            }
        };
        let work = self.m.saturating_mul(self.n).saturating_mul(self.k);
        let threads = rayon::current_num_threads();
        let batch_threads = self.count.min(threads);
        // Give each active worker enough aggregate work, even for very
        // small matrices. Above the per-product threading threshold, use
        // batch parallelism only when the batch can occupy the whole pool.
        // For irregular batches, dispatch overhead outweighs the benefit
        // of splitting small products at the regular 16K boundary.
        let work_per_worker = if self.lhs_step.is_none() || self.rhs_step.is_none() {
            32 * 1024
        } else {
            16 * 1024
        };
        if self.output_step != 0
            && batch_threads > 1
            && work <= 128 * 128 * 128
            && self.count.saturating_mul(work) >= batch_threads.saturating_mul(work_per_worker)
            && (work < gemm::get_threading_threshold() || self.count >= threads)
        {
            // Small independent products parallelize across disjoint outputs.
            // The individual GEMMs stay serial to avoid nested worker pools.
            // SAFETY: these are disjoint outputs with the prevalidated size.
            // MaybeUninit permits distributing fresh output among workers.
            let slots = unsafe {
                std::slice::from_raw_parts_mut(
                    output.cast::<std::mem::MaybeUninit<T>>(),
                    self.count * self.output_step,
                )
            };
            slots
                .par_chunks_mut(self.output_step)
                .enumerate()
                .with_min_len((2_048 / work.max(1)).max(1))
                .for_each(|(index, chunk)| {
                    compute(index, chunk.as_mut_ptr().cast(), gemm::Parallelism::None);
                });
        } else {
            let parallelism = if threads == 1 {
                gemm::Parallelism::None
            } else {
                gemm::Parallelism::Rayon(0)
            };
            for index in 0..self.count {
                compute(
                    index,
                    output.wrapping_add(self.output_offset(index)),
                    parallelism,
                );
            }
        }
        true
    }

    #[cfg(feature = "blas")]
    pub(super) fn native_parameters(&self) -> Option<NativeParameters> {
        let rank = self.lhs.layout.dims().len();
        let (ta, lda) = matrix_strides(
            self.m,
            self.k,
            self.lhs.layout.stride()[rank - 2],
            self.lhs.layout.stride()[rank - 1],
        )?;
        let (tb, ldb) = matrix_strides(
            self.k,
            self.n,
            self.rhs.layout.stride()[rank - 2],
            self.rhs.layout.stride()[rank - 1],
        )?;
        let (m, n, k) = (
            CBlasInt::try_from(self.m).ok()?,
            CBlasInt::try_from(self.n).ok()?,
            CBlasInt::try_from(self.k).ok()?,
        );
        let vector_step = if self.n == 1 && self.k > 1 {
            CBlasInt::try_from(self.rhs.layout.stride()[rank - 2]).ok()?
        } else {
            1
        };
        if vector_step == 0 {
            return None;
        }
        let (vector_rows, vector_cols) = if matches!(ta, CBlasTranspose::CBlasNoTrans) {
            (m, k)
        } else {
            (k, m)
        };
        Some(NativeParameters {
            ta,
            tb,
            lda,
            ldb,
            m,
            n,
            k,
            vector_rows,
            vector_cols,
            vector_step,
        })
    }
}

#[cfg(feature = "blas")]
pub(super) struct NativeParameters {
    pub(super) ta: CBlasTranspose,
    pub(super) tb: CBlasTranspose,
    pub(super) lda: CBlasInt,
    pub(super) ldb: CBlasInt,
    pub(super) m: CBlasInt,
    pub(super) n: CBlasInt,
    pub(super) k: CBlasInt,
    pub(super) vector_rows: CBlasInt,
    pub(super) vector_cols: CBlasInt,
    pub(super) vector_step: CBlasInt,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflowing_output_is_rejected_before_allocating_or_entering_blas() {
        let lhs_layout = Layout::new((1, usize::MAX, 1).into(), vec![0, 0, 0], 0).unwrap();
        let rhs_layout = Layout::new((1, 1, 2).into(), vec![0, 0, 0], 0).unwrap();
        let lhs = Input::new(&[0.0f32], &lhs_layout).unwrap();
        let rhs = Input::new(&[0.0f32], &rhs_layout).unwrap();
        assert!(matches!(
            batched_fused(lhs, rhs, None, 1.0, 0.0, false),
            Err(Error::StorageOutOfBounds)
        ));
    }

    #[test]
    fn constant_batch_stride_requires_the_same_increment_across_carries() {
        assert_eq!(batch_step(&[2, 3], &[24, 8]), Some(8));
        assert_eq!(batch_step(&[2, 1, 3], &[24, usize::MAX, 8]), Some(8));
        assert_eq!(batch_step(&[2, 3], &[0, 0]), Some(0));
        assert_eq!(batch_step(&[1, 1], &[usize::MAX, usize::MAX]), Some(0));
        assert_eq!(batch_step(&[2, 3], &[0, 8]), None);
        assert_eq!(batch_step(&[2, 3], &[24, 0]), None);
        assert_eq!(batch_step(&[3, 2], &[8, 24]), None);
        assert_eq!(batch_step(&[2], &[usize::MAX]), None);
    }

    #[test]
    fn offset_and_two_axis_strides_preserve_values() {
        let left = Layout::new((3, 4).into(), vec![11, 2], 1).unwrap();
        let right = Layout::new((4, 5).into(), vec![13, 2], 1).unwrap();
        let a: Vec<f32> = (0..32).map(|i| i as f32 - 8.0).collect();
        let b: Vec<f32> = (0..52).map(|i| 0.25 * (i as f32 - 8.0)).collect();
        let lhs = Input::new(&a, &left).unwrap();
        let rhs = Input::new(&b, &right).unwrap();
        let out = addmm(lhs, rhs, None, 1.0, 0.0).unwrap();
        for i in 0..3 {
            for j in 0..5 {
                let expected: f32 = (0..4).map(|p| lhs.read(i, p) * rhs.read(p, j)).sum();
                assert_eq!(out[i * 5 + j], expected);
            }
        }
    }

    #[test]
    fn parallel_gemm_batched_beta_is_applied_to_each_output() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for (count, m, k, n) in [(64, 16, 16, 19), (512, 8, 8, 8), (8, 64, 64, 64)] {
            // The RHS has two stepped axes, which makes both builds use GEMM.
            let left = Layout::contiguous((count, m, k));
            let right = Layout::new((count, k, n).into(), vec![k * n * 2, n * 2, 2], 0).unwrap();
            let a = vec![2.0f32; count * m * k];
            let b = vec![3.0f32; count * k * n * 2];
            let lhs = Input::new(&a, &left).unwrap();
            let rhs = Input::new(&b, &right).unwrap();
            let product = 3.0 * k as f32;
            let fresh = pool.install(|| batched_fused(lhs, rhs, None, 0.5, 0.0, false).unwrap());
            assert!(fresh.iter().all(|v| *v == product));
            let mut out = vec![2.0; count * m * n];
            pool.install(|| {
                batched_into(&mut out, &[count, m, n], lhs, rhs, 0.5, -3.0, false).unwrap()
            });
            assert!(out.iter().all(|v| *v == product - 6.0));
        }
    }

    #[cfg(feature = "blas")]
    #[test]
    fn native_dimensions_that_exceed_the_abi_keep_the_fallback() {
        // No allocation is necessary to check descriptor metadata. This test
        // never calls a kernel or forms an out-of-bounds input pointer.
        let huge = CBlasInt::MAX as usize + 1;
        let layout = Layout::contiguous((1, huge, 1));
        let rhs_layout = Layout::contiguous((1, 1, 1));
        let batch = StridedBatch::new(
            Input {
                values: &[0.0f32],
                layout: &layout,
            },
            Input {
                values: &[0.0f32],
                layout: &rhs_layout,
            },
            1,
            false,
        )
        .unwrap();
        assert!(batch.native_parameters().is_none());
    }
}
