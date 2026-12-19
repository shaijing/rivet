//! BLAS acceleration for structured operations and updates.

use crate::linalg::extensions::*;

macro_rules! native {
    ($ty:ty,$syr:ident,$syr2:ident,$syrk:ident,$syr2k:ident,$trsm:ident,$trsv:ident,$axpby:ident,$copy:ident,$omatcopy:ident,$rot:ident,$swap:ident) => {
        impl ExtendedFloat for $ty {
            fn native_solve_matrix(
                out: &mut [Self],
                a: Input<'_, Self>,
                rows: usize,
                cols: usize,
                o: TriangularOptions,
            ) -> bool {
                crate::lapack::init_openblas();
                let Some((physical, lda)) = matrix(a.layout) else {
                    return false;
                };
                let (Ok(m), Ok(n)) = (CBlasInt::try_from(rows), CBlasInt::try_from(cols)) else {
                    return false;
                };
                let physical_transpose = matches!(physical, CBlasTranspose::CBlasTrans);
                let uplo = if o.upper ^ physical_transpose {
                    CBlasUplo::CblasUpper
                } else {
                    CBlasUplo::CblasLower
                };
                let diag = if o.unit_diagonal {
                    CBlasDiag::CblasUnit
                } else {
                    CBlasDiag::CblasNonUnit
                };
                let left = o.side == MatrixSide::Left;
                let vector = (left && cols == 1) || (!left && rows == 1);
                // A right-side vector solve X*op(A)=B is the column-vector
                // equation op(A)^T*X^T=B^T. Uplo still describes physical A.
                let trans = if physical_transpose ^ o.transpose ^ (vector && !left) {
                    CBlasTranspose::CBlasTrans
                } else {
                    CBlasTranspose::CBlasNoTrans
                };
                // SAFETY: complete A span, square shape, every batch diagonal,
                // ABI dimensions, and the exact exclusive output were checked.
                // Output is contiguous and cannot alias the borrowed A.
                unsafe {
                    if vector {
                        $trsv(
                            CBlasLayout::CBlasRowMajor,
                            uplo,
                            trans,
                            diag,
                            if left { m } else { n },
                            a.ptr(),
                            lda,
                            out.as_mut_ptr(),
                            1,
                        );
                    } else {
                        $trsm(
                            CBlasLayout::CBlasRowMajor,
                            if left {
                                CBlasSide::CblasLeft
                            } else {
                                CBlasSide::CblasRight
                            },
                            uplo,
                            trans,
                            diag,
                            m,
                            n,
                            1.0,
                            a.ptr(),
                            lda,
                            out.as_mut_ptr(),
                            n,
                        );
                    }
                }
                true
            }
            fn native_rank(
                out: &mut [Self],
                a: Input<'_, Self>,
                b: Option<Input<'_, Self>>,
                kind: RankUpdate,
                transpose: bool,
                alpha: Self,
            ) -> bool {
                crate::lapack::init_openblas();
                let order = CBlasLayout::CBlasRowMajor;
                let upper = CBlasUplo::CblasUpper;
                match kind {
                    RankUpdate::One | RankUpdate::Two => {
                        let Some((n, inc)) = vector(a) else {
                            return false;
                        };
                        let bv = if let Some(b) = b {
                            let Some((_, i)) = vector(b) else {
                                return false;
                            };
                            Some((b, i))
                        } else {
                            None
                        };
                        // SAFETY: checked rank-one spans and n*n owned output.
                        unsafe {
                            if let Some((b, i)) = bv {
                                $syr2(
                                    order,
                                    upper,
                                    n,
                                    alpha,
                                    a.ptr(),
                                    inc,
                                    b.ptr(),
                                    i,
                                    out.as_mut_ptr(),
                                    n,
                                )
                            } else {
                                $syr(order, upper, n, alpha, a.ptr(), inc, out.as_mut_ptr(), n)
                            }
                        }
                    }
                    RankUpdate::Gram | RankUpdate::TwoK => {
                        let Some((ta, lda)) = matrix(a.layout) else {
                            return false;
                        };
                        let transposed = matches!(ta, CBlasTranspose::CBlasTrans) ^ transpose;
                        let trans = if transposed {
                            CBlasTranspose::CBlasTrans
                        } else {
                            CBlasTranspose::CBlasNoTrans
                        };
                        let (n, k) = if transpose {
                            (a.layout.dims()[1], a.layout.dims()[0])
                        } else {
                            (a.layout.dims()[0], a.layout.dims()[1])
                        };
                        let (Ok(n), Ok(k)) = (CBlasInt::try_from(n), CBlasInt::try_from(k)) else {
                            return false;
                        };
                        let other = if let Some(b) = b {
                            let Some((tb, ldb)) = matrix(b.layout) else {
                                return false;
                            };
                            if matches!(ta, CBlasTranspose::CBlasTrans)
                                != matches!(tb, CBlasTranspose::CBlasTrans)
                            {
                                return false;
                            }
                            Some((b, ldb))
                        } else {
                            None
                        };
                        // SAFETY: dimensions, layouts and matching rank-k spans
                        // checked; update only the upper triangle of owned C.
                        unsafe {
                            if let Some((b, ldb)) = other {
                                $syr2k(
                                    order,
                                    upper,
                                    trans,
                                    n,
                                    k,
                                    alpha,
                                    a.ptr(),
                                    lda,
                                    b.ptr(),
                                    ldb,
                                    1.0,
                                    out.as_mut_ptr(),
                                    n,
                                )
                            } else {
                                $syrk(
                                    order,
                                    upper,
                                    trans,
                                    n,
                                    k,
                                    alpha,
                                    a.ptr(),
                                    lda,
                                    1.0,
                                    out.as_mut_ptr(),
                                    n,
                                )
                            }
                        }
                    }
                }
                true
            }
            fn native_axpby(out: &mut [Self], x: Input<'_, Self>, alpha: Self, beta: Self) -> bool {
                crate::lapack::init_openblas();
                let Some((n, inc)) = vector(x) else {
                    return false;
                };
                // SAFETY: exact peer shapes and exclusive contiguous output.
                unsafe { $axpby(n, alpha, x.ptr(), inc, beta, out.as_mut_ptr(), 1) };
                true
            }
            fn native_copy(
                out: &mut [Self],
                x: Input<'_, Self>,
                transpose: bool,
                alpha: Self,
            ) -> bool {
                crate::lapack::init_openblas();
                if !transpose
                    && alpha == 1.0
                    && let Some((n, inc)) = vector(x)
                {
                    // SAFETY: logical input length matches exclusive output.
                    unsafe { $copy(n, x.ptr(), inc, out.as_mut_ptr(), 1) };
                    return true;
                }
                let Some((ta, lda)) = matrix(x.layout) else {
                    return false;
                };
                let physical_trans = matches!(ta, CBlasTranspose::CBlasTrans);
                let (rows, cols) = if physical_trans {
                    (x.layout.dims()[1], x.layout.dims()[0])
                } else {
                    (x.layout.dims()[0], x.layout.dims()[1])
                };
                let out_cols = if transpose {
                    x.layout.dims()[0]
                } else {
                    x.layout.dims()[1]
                };
                let (Ok(rows), Ok(cols), Ok(out_cols)) = (
                    CBlasInt::try_from(rows),
                    CBlasInt::try_from(cols),
                    CBlasInt::try_from(out_cols),
                ) else {
                    return false;
                };
                let trans = if physical_trans ^ transpose {
                    CBlasTranspose::CBlasTrans
                } else {
                    CBlasTranspose::CBlasNoTrans
                };
                // SAFETY: physical matrix dimensions and stride checked;
                // destination is separate, contiguous and correctly shaped.
                unsafe {
                    $omatcopy(
                        CBlasLayout::CBlasRowMajor,
                        trans,
                        rows,
                        cols,
                        alpha,
                        x.ptr(),
                        lda,
                        out.as_mut_ptr(),
                        out_cols,
                    )
                };
                true
            }
            fn native_rotate(x: &mut [Self], y: &mut [Self], c: Self, s: Self) -> bool {
                crate::lapack::init_openblas();
                let Ok(n) = CBlasInt::try_from(x.len()) else {
                    return false;
                };
                // SAFETY: separate exclusive allocations of matching length.
                unsafe { $rot(n, x.as_mut_ptr(), 1, y.as_mut_ptr(), 1, c, s) };
                true
            }
            fn native_swap(x: &mut [Self], y: &mut [Self]) -> bool {
                crate::lapack::init_openblas();
                let Ok(n) = CBlasInt::try_from(x.len()) else {
                    return false;
                };
                // SAFETY: separate exclusive allocations of matching length.
                unsafe { $swap(n, x.as_mut_ptr(), 1, y.as_mut_ptr(), 1) };
                true
            }
        }
    };
}
native!(
    f32,
    cblas_ssyr,
    cblas_ssyr2,
    cblas_ssyrk,
    cblas_ssyr2k,
    cblas_strsm,
    cblas_strsv,
    cblas_saxpby,
    cblas_scopy,
    cblas_somatcopy,
    cblas_srot,
    cblas_sswap
);
native!(
    f64,
    cblas_dsyr,
    cblas_dsyr2,
    cblas_dsyrk,
    cblas_dsyr2k,
    cblas_dtrsm,
    cblas_dtrsv,
    cblas_daxpby,
    cblas_dcopy,
    cblas_domatcopy,
    cblas_drot,
    cblas_dswap
);
