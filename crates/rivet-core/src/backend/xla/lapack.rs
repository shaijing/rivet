//! Dense CPU factorizations. The ABI uses one row-major matrix and one
//! buffer per result, with the same ordering as the public tensor methods.
use super::buffer::CpuBuffer;
use crate::{OpId, host_kernels::kernels::linalg::lapack::Factor};
use rivet_pjrt::{PjrtClient, ffi::*};

macro_rules! handlers {
    ($($op:ident),*) => {
        pub(super) fn register(client: &PjrtClient) -> rivet_pjrt::Result<()> {
            $(
                struct $op;
                impl CpuHandler for $op {
                    const NAME: &'static str = crate::ir::vendor_target(OpId::$op,crate::LoweringTarget::Cpu).unwrap();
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
unsafe fn factor<T: Factor + crate::BufferElement>(
    op: OpId,
    m: usize,
    n: usize,
    a: FfiBuffer<'_>,
    outputs: &[FfiBuffer<'_>],
) -> Result<(), FfiError> {
    let input = CpuBuffer::<T>::new(&a)?;
    let mut buffers = outputs
        .iter()
        .map(CpuBuffer::<T>::new)
        .collect::<Result<Vec<_>, _>>()?;
    for (i, dst) in buffers.iter().enumerate() {
        if dst.overlaps(&input) || buffers[..i].iter().any(|other| dst.overlaps(other)) {
            return Err(invalid());
        }
    }
    // SAFETY: the CPU frame is live and all nonempty ranges are disjoint.
    let input = unsafe { input.input()? }.as_slice();
    let mut out = Vec::with_capacity(buffers.len());
    for (i, b) in buffers.iter_mut().enumerate() {
        // POTRF, SYEV and tall QR overwrite their input matrix in place.
        let inplace = matches!((op, i), (OpId::Cholesky, 0) | (OpId::Eigh, 1))
            || (op == OpId::Qr && i == 0 && m >= n);
        // SAFETY: the overlap check covers input and all other result slots.
        let output = unsafe { b.output(inplace.then_some(input))? };
        out.push(output.into_mut_slice());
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
    .map_err(|err| super::diagnostic::report(err.into()))
}
