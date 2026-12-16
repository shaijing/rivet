//! Scalar implementations and optional BLAS entry points.
use super::*;
#[cfg(feature = "blas")]
pub(super) fn matrix(layout: &Layout) -> Option<(CBlasTranspose, CBlasInt)> {
    let [rows, cols] = *layout.dims() else {
        return None;
    };
    let [rs, cs] = *layout.stride() else {
        return None;
    };
    matrix_strides(rows, cols, rs, cs)
}

#[cfg(feature = "blas")]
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
                #[cfg(not(feature = "blas"))]
                return unsafe { batch.gemm(output, alpha, beta) };
                #[cfg(feature = "blas")]
                {
                    let Some(p) = batch.native_parameters() else {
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
                        if batch.n == 1 {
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
                        } else {
                            for index in 0..batch.count {
                                $gemm(
                                    CBlasLayout::CBlasRowMajor,
                                    p.ta,
                                    p.tb,
                                    p.m,
                                    p.n,
                                    p.k,
                                    alpha,
                                    a.add(batch.lhs_offset(index)),
                                    p.lda,
                                    b.add(batch.rhs_offset(index)),
                                    p.ldb,
                                    batch.beta(index, beta),
                                    c.add(batch.output_offset(index)),
                                    p.n,
                                );
                            }
                        }
                    }
                    true
                }
            }

            #[cfg(feature = "blas")]
            fn native_asum(input: Input<'_, Self>) -> Option<Self> {
                let len = input.layout.checked_elem_count().ok()?;
                if len == 0 {
                    return Some(0.0);
                }
                let step = if len == 1 || input.layout.is_contiguous() {
                    1
                } else if input.layout.dims().len() == 1 && input.layout.stride()[0] > 0 {
                    input.layout.stride()[0]
                } else {
                    return None;
                };
                let (len, step) = (
                    CBlasInt::try_from(len).ok()?,
                    CBlasInt::try_from(step).ok()?,
                );
                // SAFETY: Input::new validated the whole span; increments
                // positive and both integers fit the native ABI.
                Some(unsafe { $asum(len, input.ptr(), step) })
            }

            #[cfg(feature = "blas")]
            fn native_gram(input: Input<'_, Self>, output: &mut [Self], transpose: bool) -> bool {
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

            #[cfg(feature = "blas")]
            fn native_symmetric(
                a: Input<'_, Self>,
                b: Input<'_, Self>,
                output: &mut [Self],
                upper: bool,
            ) -> bool {
                let Some((ta, lda)) = matrix(a.layout) else {
                    return false;
                };
                let Some((tb, ldb)) = matrix(b.layout) else {
                    return false;
                };
                let n = a.layout.dims()[0];
                let cols = b.layout.dims()[1];
                let (Ok(n), Ok(cols)) = (CBlasInt::try_from(n), CBlasInt::try_from(cols)) else {
                    return false;
                };
                let uplo = if upper ^ (matches!(ta, CBlasTranspose::CBlasTrans)) {
                    CBlasUplo::CblasUpper
                } else {
                    CBlasUplo::CblasLower
                };
                if cols == 1 {
                    let step = if n == 1 { 1 } else { b.layout.stride()[0] };
                    let Ok(step) = CBlasInt::try_from(step) else {
                        return false;
                    };
                    if step == 0 {
                        return false;
                    }
                    // SAFETY: square symmetric matrix, selected triangle,
                    // positive-stride input vector, and fresh output checked.
                    unsafe {
                        $symv(
                            CBlasLayout::CBlasRowMajor,
                            uplo,
                            n,
                            1.0,
                            a.ptr(),
                            lda,
                            b.ptr(),
                            step,
                            0.0,
                            output.as_mut_ptr(),
                            1,
                        )
                    }
                    return true;
                }
                if !matches!(tb, CBlasTranspose::CBlasNoTrans) {
                    return false;
                }
                // SAFETY: validated square A, row-major B and output spans,
                // leading dimensions, and checked ABI sizes.
                unsafe {
                    $symm(
                        CBlasLayout::CBlasRowMajor,
                        CBlasSide::CblasLeft,
                        uplo,
                        n,
                        cols,
                        1.0,
                        a.ptr(),
                        lda,
                        b.ptr(),
                        ldb,
                        0.0,
                        output.as_mut_ptr(),
                        cols,
                    )
                }
                true
            }

            #[cfg(feature = "blas")]
            fn native_triangular(
                a: Input<'_, Self>,
                output: &mut [Self],
                cols: usize,
                upper: bool,
                unit: bool,
            ) -> bool {
                let Some((ta, lda)) = matrix(a.layout) else {
                    return false;
                };
                let (Ok(n), Ok(cols)) = (
                    CBlasInt::try_from(a.layout.dims()[0]),
                    CBlasInt::try_from(cols),
                ) else {
                    return false;
                };
                let uplo = if upper ^ (matches!(ta, CBlasTranspose::CBlasTrans)) {
                    CBlasUplo::CblasUpper
                } else {
                    CBlasUplo::CblasLower
                };
                let diagonal = if unit {
                    CBlasDiag::CblasUnit
                } else {
                    CBlasDiag::CblasNonUnit
                };
                if cols == 1 {
                    // SAFETY: validated matrix and owned contiguous vector;
                    // transpose/triangle flags describe the physical matrix.
                    unsafe {
                        $trsv(
                            CBlasLayout::CBlasRowMajor,
                            uplo,
                            ta,
                            diagonal,
                            n,
                            a.ptr(),
                            lda,
                            output.as_mut_ptr(),
                            1,
                        )
                    }
                    return true;
                }
                // SAFETY: square triangular A, checked non-zero diagonal
                // unless unit, validated spans, and exclusive fresh output.
                unsafe {
                    $trsm(
                        CBlasLayout::CBlasRowMajor,
                        CBlasSide::CblasLeft,
                        uplo,
                        ta,
                        diagonal,
                        n,
                        cols,
                        1.0,
                        a.ptr(),
                        lda,
                        output.as_mut_ptr(),
                        cols,
                    )
                }
                true
            }

            #[cfg(feature = "blas")]
            unsafe fn native_product(
                product: &Product<'_, Self>,
                output: *mut Self,
                alpha: Self,
                beta: Self,
            ) -> bool {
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

            #[cfg(feature = "blas")]
            fn native_outer(
                x: Input<'_, Self>,
                y: Input<'_, Self>,
                output: &mut [Self],
                alpha: Self,
            ) -> bool {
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

            #[cfg(feature = "blas")]
            fn native_axpy(output: &mut [Self], x: Input<'_, Self>, alpha: Self) -> bool {
                let Some((n, inc)) = extensions::vector(x) else {
                    return false;
                };
                // SAFETY: caller provides matching logical lengths and a
                // validated positive-stride input. Exclusive output ownership
                // rules out input aliasing.
                unsafe { $axpy(n, alpha, x.ptr(), inc, output.as_mut_ptr(), 1) }
                true
            }

            #[cfg(feature = "blas")]
            fn native_scale(output: &mut [Self], alpha: Self) -> bool {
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
