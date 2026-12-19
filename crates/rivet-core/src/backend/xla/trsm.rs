//! Row-major CPU FFI for left/right triangular solves, with broadcast
//! and vector reshaping handled by StableHLO before the call.
use super::buffer::CpuBuffer;
use crate::{MatrixSide, TriangularOptions};
use rivet_blas_sys::cblas::prelude::*;
use rivet_pjrt::ffi::*;

pub(super) struct Trsm;
impl CpuHandler for Trsm {
    const NAME: &'static str =
        crate::ir::vendor_target(crate::OpId::TriangularSolve, crate::LoweringTarget::Cpu)
            .expect("TRSM registration");
    fn execute(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        let invalid = || FfiError::invalid_argument("invalid rivet_cpu_trsm_v1 signature");
        if frame.input_count() != 3 || frame.output_count() != 1 {
            return Err(invalid());
        }
        let FfiInput::Buffer { buffer: a } = frame.input(0)?;
        let FfiInput::Buffer { buffer: b } = frame.input(1)?;
        let FfiInput::Buffer { buffer: flags } = frame.input(2)?;
        let FfiOutput::Buffer { buffer: y } = frame.output(0)?;
        if flags.element_type() != FfiBufferType::I32
            || flags.rank() != 0
            || a.element_type() != b.element_type()
            || b.element_type() != y.element_type()
            || b.dimensions() != y.dimensions()
        {
            return Err(invalid());
        }
        let flags = CpuBuffer::<i32>::new(&flags)?;
        // SAFETY: a rank-zero i32 input on the CPU has one initialized value.
        let bits = unsafe { flags.input()? }.as_slice()[0];
        let o = u8::try_from(bits)
            .ok()
            .and_then(TriangularOptions::from_flags)
            .ok_or_else(invalid)?;
        let [batch @ .., m, n] = b.dimensions() else {
            return Err(invalid());
        };
        let [ab @ .., r, c] = a.dimensions() else {
            return Err(invalid());
        };
        let left = o.side == MatrixSide::Left;
        if ab != batch || r != c || r != if left { m } else { n } {
            return Err(invalid());
        }
        let dim = |v: i64| CBlasInt::try_from(v).map_err(|_| invalid());
        let (rows, cols, lda) = (dim(*m)?, dim(*n)?, dim(*r)?);
        let side = if left {
            CBlasSide::CblasLeft
        } else {
            CBlasSide::CblasRight
        };
        let uplo = if o.upper {
            CBlasUplo::CblasUpper
        } else {
            CBlasUplo::CblasLower
        };
        let trans = if o.transpose {
            CBlasTranspose::CBlasTrans
        } else {
            CBlasTranspose::CBlasNoTrans
        };
        crate::host_kernels::init_openblas();
        let diag = if o.unit_diagonal {
            CBlasDiag::CblasUnit
        } else {
            CBlasDiag::CblasNonUnit
        };
        macro_rules! solve {
            ($ty:ty,$blas:ident) => {{
                let matrix = CpuBuffer::<$ty>::new(&a)?;
                let rhs = CpuBuffer::<$ty>::new(&b)?;
                let mut result = CpuBuffer::<$ty>::new(&y)?;
                if result.overlaps(&matrix) {
                    return Err(invalid());
                }
                // SAFETY: matrix is a checked, initialized input, disjoint from Y.
                let a = unsafe { matrix.input()? };
                if a.is_empty() || *m == 0 || *n == 0 {
                    return Ok(());
                }
                let width = lda as usize;
                let stride = rows as usize * cols as usize;
                if !o.unit_diagonal {
                    for (batch, matrix) in a.as_slice().chunks_exact(width * width).enumerate() {
                        for i in 0..width {
                            if matrix[i * (width + 1)] == 0.0 {
                                return Err(super::diagnostic::report(
                                    crate::Error::BatchedSingularMatrix { batch, index: i },
                                ));
                            }
                        }
                    }
                }
                // SAFETY: RHS can alias the destination, but is never borrowed
                // as a slice. The output cannot overlap the matrix borrow.
                let mut y = unsafe { result.output_from(&rhs)? };
                for (matrix, output) in a
                    .as_slice()
                    .chunks_exact(width * width)
                    .zip(y.as_mut_slice().chunks_exact_mut(stride))
                {
                    // SAFETY: checked batch shapes and strides, disjoint allocations.
                    unsafe {
                        $blas(
                            CBlasLayout::CBlasRowMajor,
                            side,
                            uplo,
                            trans,
                            diag,
                            rows,
                            cols,
                            1.0,
                            matrix.as_ptr(),
                            lda,
                            output.as_mut_ptr(),
                            cols,
                        );
                    }
                }
            }};
        }
        match a.element_type() {
            FfiBufferType::F32 => solve!(f32, cblas_strsm),
            FfiBufferType::F64 => solve!(f64, cblas_dtrsm),
            _ => return Err(invalid()),
        }
        Ok(())
    }
}
