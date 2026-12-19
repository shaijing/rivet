//! Scalar implementations and BLAS entry points.

use crate::linalg::*;

pub(super) fn matrix(layout: LayoutRef<'_>) -> Option<(CBlasTranspose, CBlasInt)> {
    let [rows, cols] = *layout.dims() else {
        return None;
    };
    let [rs, cs] = *layout.stride() else {
        return None;
    };
    matrix_strides(rows, cols, rs, cs)
}

pub(super) fn matrix_strides(
    rows: usize,
    cols: usize,
    rs: usize,
    cs: usize,
) -> Option<(CBlasTranspose, CBlasInt)> {
    if (cols <= 1 || cs == 1) && (rows <= 1 || rs >= cols) {
        Some((
            CBlasTranspose::CBlasNoTrans,
            CBlasInt::try_from(if rows <= 1 { cols } else { rs }).ok()?,
        ))
    } else if (rows <= 1 || rs == 1) && (cols <= 1 || cs >= rows) {
        Some((
            CBlasTranspose::CBlasTrans,
            CBlasInt::try_from(if cols <= 1 { rows } else { cs }).ok()?,
        ))
    } else {
        None
    }
}

macro_rules! impl_float {
    ($ty:ty, $gemm:ident, $gemv:ident, $ger:ident, $axpy:ident, $scal:ident, $asum:ident, $syrk:ident, $symm:ident, $symv:ident, $trsm:ident, $trsv:ident) => {
        impl LinearFloat for $ty {
            fn from_f64(value: f64) -> Self {
                value as Self
            }
            fn to_f64(self) -> f64 {
                self as f64
            }

            unsafe fn strided_product(
                batch: &StridedBatch<'_, Self>,
                output: *mut Self,
                alpha: Self,
                beta: Self,
            ) -> bool {
                crate::lapack::init_openblas();
                let Some(p) = batch.gemv_parameters() else {
                    return unsafe { batch.gemm(output, alpha, beta) };
                };
                let a = batch.lhs.values.as_ptr();
                let b = batch.rhs.values.as_ptr();
                let c = output;
                // SAFETY: Input::new checked the complete input spans.
                // StridedBatch maps indices into the validated batch prefix. The caller
                // validated the exact, non-empty output. All native matrix
                // dimensions/increments were checked once above. Inputs
                // can alias each other, but never the exclusive output. A
                // reduction deliberately accumulates serially into C.
                unsafe {
                    for index in 0..batch.count {
                        $gemv(
                            CBlasLayout::CBlasRowMajor,
                            p.ta,
                            p.vector_rows,
                            p.vector_cols,
                            alpha,
                            a.add(batch.lhs_offset(index)),
                            p.lda,
                            b.add(batch.rhs_offset(index)),
                            p.vector_step,
                            batch.beta(index, beta),
                            c.add(batch.output_offset(index)),
                            1,
                        );
                    }
                }
                true
            }

            fn native_gram(input: Input<'_, Self>, output: &mut [Self], transpose: bool) -> bool {
                crate::lapack::init_openblas();
                let Some((stored_transpose, lda)) = matrix(input.layout) else {
                    return false;
                };
                let rows = input.layout.dims()[0];
                let cols = input.layout.dims()[1];
                let (n, k) = if transpose {
                    (cols, rows)
                } else {
                    (rows, cols)
                };
                let (Ok(n), Ok(k)) = (CBlasInt::try_from(n), CBlasInt::try_from(k)) else {
                    return false;
                };
                let trans = if (matches!(stored_transpose, CBlasTranspose::CBlasTrans)) ^ transpose
                {
                    CBlasTranspose::CBlasTrans
                } else {
                    CBlasTranspose::CBlasNoTrans
                };
                // SAFETY: matrix metadata, complete storage span, and output
                // size checked; the caller handles empty dimensions.
                unsafe {
                    $syrk(
                        CBlasLayout::CBlasRowMajor,
                        CBlasUplo::CblasUpper,
                        trans,
                        n,
                        k,
                        1.0,
                        input.ptr(),
                        lda,
                        0.0,
                        output.as_mut_ptr(),
                        n,
                    )
                }
                true
            }

            unsafe fn native_product(
                product: &Product<'_, Self>,
                output: *mut Self,
                alpha: Self,
                beta: Self,
            ) -> bool {
                crate::lapack::init_openblas();
                let Product { lhs, rhs, m, n, k } = *product;
                let (Some((ta, lda)), Some((tb, ldb)), Ok(m), Ok(n), Ok(k)) = (
                    matrix(lhs.layout),
                    matrix(rhs.layout),
                    CBlasInt::try_from(m),
                    CBlasInt::try_from(n),
                    CBlasInt::try_from(k),
                ) else {
                    return false;
                };
                if n == 1 {
                    let step = if k == 1 { 1 } else { rhs.layout.stride()[0] };
                    let Ok(step) = CBlasInt::try_from(step) else {
                        return false;
                    };
                    if step == 0 {
                        return false;
                    }
                    let (rows, cols) = if matches!(ta, CBlasTranspose::CBlasNoTrans) {
                        (m, k)
                    } else {
                        (k, m)
                    };
                    // SAFETY: validated matrix span, positive vector stride,
                    // checked ABI sizes, and exactly m output elements.
                    unsafe {
                        $gemv(
                            CBlasLayout::CBlasRowMajor,
                            ta,
                            rows,
                            cols,
                            alpha,
                            lhs.ptr(),
                            lda,
                            rhs.ptr(),
                            step,
                            beta,
                            output,
                            1,
                        )
                    }
                    return true;
                }
                // SAFETY: checked input spans and shapes, non-zero dimensions,
                // valid leading dimensions, exclusive output, and checked ABI sizes.
                unsafe {
                    $gemm(
                        CBlasLayout::CBlasRowMajor,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha,
                        lhs.ptr(),
                        lda,
                        rhs.ptr(),
                        ldb,
                        beta,
                        output,
                        n,
                    );
                }
                true
            }

            fn native_outer(
                x: Input<'_, Self>,
                y: Input<'_, Self>,
                output: &mut [Self],
                alpha: Self,
            ) -> bool {
                crate::lapack::init_openblas();
                let m = x.layout.dims()[0];
                let n = y.layout.dims()[0];
                let xs = if m <= 1 { 1 } else { x.layout.stride()[0] };
                let ys = if n <= 1 { 1 } else { y.layout.stride()[0] };
                if xs == 0 || ys == 0 {
                    return false;
                }
                let (Ok(m), Ok(n), Ok(xs), Ok(ys)) = (
                    CBlasInt::try_from(m),
                    CBlasInt::try_from(n),
                    CBlasInt::try_from(xs),
                    CBlasInt::try_from(ys),
                ) else {
                    return false;
                };
                // SAFETY: rank-1 input spans validated, dimensions positive,
                // increments positive, output fresh and exactly m*n elements.
                unsafe {
                    $ger(
                        CBlasLayout::CBlasRowMajor,
                        m,
                        n,
                        alpha,
                        x.ptr(),
                        xs,
                        y.ptr(),
                        ys,
                        output.as_mut_ptr(),
                        n,
                    )
                }
                true
            }

            fn native_axpy(output: &mut [Self], x: Input<'_, Self>, alpha: Self) -> bool {
                crate::lapack::init_openblas();
                let Some((n, inc)) = extensions::vector(x) else {
                    return false;
                };
                // SAFETY: caller provides matching logical lengths and a
                // validated positive-stride input. Exclusive output ownership
                // rules out input aliasing.
                unsafe { $axpy(n, alpha, x.ptr(), inc, output.as_mut_ptr(), 1) }
                true
            }

            fn native_scale(output: &mut [Self], alpha: Self) -> bool {
                crate::lapack::init_openblas();
                let Ok(n) = CBlasInt::try_from(output.len()) else {
                    return false;
                };
                // SAFETY: the entire mutable contiguous slice is owned.
                unsafe { $scal(n, alpha, output.as_mut_ptr(), 1) }
                true
            }
        }
    };
}

impl_float!(
    f32,
    cblas_sgemm,
    cblas_sgemv,
    cblas_sger,
    cblas_saxpy,
    cblas_sscal,
    cblas_sasum,
    cblas_ssyrk,
    cblas_ssymm,
    cblas_ssymv,
    cblas_strsm,
    cblas_strsv
);
impl_float!(
    f64,
    cblas_dgemm,
    cblas_dgemv,
    cblas_dger,
    cblas_daxpy,
    cblas_dscal,
    cblas_dasum,
    cblas_dsyrk,
    cblas_dsymm,
    cblas_dsymv,
    cblas_dtrsm,
    cblas_dtrsv
);
