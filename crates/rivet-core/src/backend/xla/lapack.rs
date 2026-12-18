//! Dense CPU factorizations. The ABI uses one row-major matrix and one
//! buffer per result, with the same ordering as the public tensor methods.
use crate::{OpId, backend::native::kernels::linalg::lapack::Factor};
use rivet_pjrt::{PjrtClient, ffi::*};
use std::mem::size_of;

macro_rules! handlers {
    ($($op:ident),*) => {
        pub(super) fn register(client: &PjrtClient) -> rivet_pjrt::Result<()> {
            $(
                struct $op;
                impl CpuHandler for $op {
                    const NAME: &'static str = crate::ir::factor_target(OpId::$op,crate::LoweringTarget::Cpu).unwrap();
                    fn execute(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
                        run(OpId::$op, frame)
                    }
                }
                client.register_cpu_handler::<$op>()?;
            )*
            Ok(())
        }
    };
}
handlers!(Cholesky, Lu, Qr, Svd, Eigh);

fn invalid() -> FfiError {
    FfiError::invalid_argument("invalid matrix factorization signature")
}

pub(super) fn buffers<'a>(
    op: OpId,
    frame: &FfiCallFrame<'a>,
) -> Result<(FfiBuffer<'a>, Vec<FfiBuffer<'a>>), FfiError> {
    if frame.input_count() != 1 {
        return Err(invalid());
    }
    let FfiInput::Buffer { buffer: a } = frame.input(0)?;
    let &[m, n] = a.dimensions() else {
        return Err(invalid());
    };
    if !(0..=i32::MAX as i64).contains(&m) || !(0..=i32::MAX as i64).contains(&n) {
        return Err(invalid());
    }
    let k = m.min(n);
    let shapes: &[&[i64]] = match op {
        OpId::Cholesky if m == n => &[&[n, n]],
        OpId::Eigh if m == n => &[&[n], &[n, n]],
        OpId::Lu => &[&[m, m], &[m, k], &[k, n]],
        OpId::Qr => &[&[m, k], &[k, n]],
        OpId::Svd => &[&[m, k], &[k], &[k, n]],
        _ => return Err(invalid()),
    };
    if frame.output_count() != shapes.len() {
        return Err(invalid());
    }
    let mut outputs = Vec::with_capacity(shapes.len());
    for (i, &shape) in shapes.iter().enumerate() {
        let FfiOutput::Buffer { buffer } = frame.output(i)?;
        if buffer.element_type() != a.element_type() || buffer.dimensions() != shape {
            return Err(invalid());
        }
        outputs.push(buffer);
    }
    Ok((a, outputs))
}

fn run(op: OpId, frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    let (a, outputs) = buffers(op, frame)?;
    let &[m, n] = a.dimensions() else {
        return Err(invalid());
    };
    // SAFETY: we verified the complete output signature above. T matches
    // every buffer and is a real type for which zero bytes are a valid value.
    unsafe {
        match a.element_type() {
            FfiBufferType::F32 => factor::<f32>(op, m as _, n as _, a, &outputs),
            FfiBufferType::F64 => factor::<f64>(op, m as _, n as _, a, &outputs),
            _ => Err(invalid()),
        }
    }
}

// SAFETY: the caller must check all input and output shapes and types
// against the routine signature and choose the matching f32 or f64.
unsafe fn factor<T: Factor + Copy>(
    op: OpId,
    m: usize,
    n: usize,
    a: FfiBuffer<'_>,
    outputs: &[FfiBuffer<'_>],
) -> Result<(), FfiError> {
    let mut ranges = Vec::new();
    for b in std::iter::once(&a).chain(outputs) {
        let bytes = b
            .element_count()?
            .checked_mul(size_of::<T>())
            .ok_or_else(invalid)?;
        if bytes == 0 {
            continue;
        }
        // SAFETY: a live execution frame owns these CPU buffers.
        let ptr = unsafe { b.data() };
        let start = ptr as usize;
        let end = start.checked_add(bytes).ok_or_else(invalid)?;
        if start == 0
            || !ptr.cast::<T>().is_aligned()
            || bytes > isize::MAX as usize
            || ranges.iter().any(|&(lo, hi)| start < hi && lo < end)
        {
            return Err(invalid());
        }
        ranges.push((start, end));
    }
    // SAFETY: run checked the f32/f64 types, ranks and dimensions. The ranges
    // above are aligned and disjoint. No PJRT pointer escapes this invocation.
    let input = if m == 0 || n == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(a.data().cast::<T>(), m * n) }
    };
    let mut out = Vec::with_capacity(outputs.len());
    for (i, b) in outputs.iter().enumerate() {
        let len = b.element_count()?;
        if len == 0 {
            out.push(&mut [][..]);
            continue;
        }
        let ptr = unsafe { b.data() }.cast::<T>();
        // SAFETY: initialize the entire result before forming a Rust slice.
        // POTRF, SYEV and tall QR overwrite their matrix in place.
        unsafe {
            if matches!((op, i), (OpId::Cholesky, 0) | (OpId::Eigh, 1))
                || (op == OpId::Qr && i == 0 && m >= n)
            {
                ptr.copy_from_nonoverlapping(input.as_ptr(), len);
            } else {
                ptr.write_bytes(0, len);
            }
            out.push(std::slice::from_raw_parts_mut(ptr, len));
        }
    }
    match (op, out.as_mut_slice()) {
        (OpId::Cholesky, [l]) => T::potrf(n, l),
        (OpId::Eigh, [w, v]) => T::syev(n, v, w),
        (OpId::Qr, [q, r]) if m >= n => T::geqrf(m, n, q, r),
        (OpId::Qr, [q, r]) => {
            let mut work = input.to_vec();
            T::geqrf(m, n, &mut work, r).map(|()| q.copy_from_slice(&work[..q.len()]))
        }
        (OpId::Lu, [p, l, u]) => T::getrf(m, n, &mut input.to_vec(), p, l, u),
        (OpId::Svd, [u, s, v]) => T::gesvd(m, n, &mut input.to_vec(), u, s, v),
        _ => return Err(invalid()),
    }
    .map_err(|e| FfiError::invalid_argument(e.to_string()))
}
