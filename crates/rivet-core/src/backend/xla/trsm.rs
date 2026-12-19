//! Row-major CPU FFI for left/right triangular solves, with broadcast
//! and vector reshaping handled by StableHLO before the call.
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
        // SAFETY: a rank-zero i32 input on the CPU has one initialized value.
        let bits = unsafe { flags.data().cast::<i32>().read_unaligned() };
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
        let count = b.element_count()?;
        let acount = a.element_count()?;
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
                if count == 0 {
                    return Ok(());
                }
                let width = lda as usize;
                let stride = rows as usize * cols as usize;
                // SAFETY: PJRT provides dense CPU arrays for the checked shapes
                // and types. A must remain read-only. BLAS overwrites the output,
                // which may alias B, so copy with overlap support before solving.
                unsafe {
                    let a = a.data().cast::<$ty>();
                    let b = b.data().cast::<$ty>();
                    let y = y.data().cast::<$ty>();
                    if a == y
                        || acount > isize::MAX as usize / size_of::<$ty>()
                        || count > isize::MAX as usize / size_of::<$ty>()
                    {
                        return Err(invalid());
                    }
                    if !o.unit_diagonal {
                        for offset in (0..acount).step_by(width * width) {
                            for i in 0..width {
                                if *a.add(offset + i * (width + 1)) == 0.0 {
                                    return Err(super::diagnostic::report(
                                        crate::Error::BatchedSingularMatrix {
                                            batch: offset / (width * width),
                                            index: i,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                    std::ptr::copy(b, y, count);
                    for i in 0..count / stride {
                        $blas(
                            CBlasLayout::CBlasRowMajor,
                            side,
                            uplo,
                            trans,
                            diag,
                            rows,
                            cols,
                            1.0,
                            a.add(i * width * width),
                            lda,
                            y.add(i * stride),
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
