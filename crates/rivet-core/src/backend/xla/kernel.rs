//! Stateless, row-major CPU custom calls for Rivet primitives. The call
//! carries the operation and typed parameters, never a pointer into the JIT.
use crate::{Device, OpId, Tensor, ir};
use half::{bf16, f16};
use rivet_pjrt::ffi::*;

pub(super) struct Kernel;

fn invalid(e: impl std::fmt::Display) -> FfiError {
    FfiError::invalid_argument(e.to_string())
}

fn read(b: FfiBuffer<'_>) -> Result<Tensor, FfiError> {
    let shape = b
        .dimensions()
        .iter()
        .map(|&n| usize::try_from(n).map_err(invalid))
        .collect::<Result<Vec<_>, _>>()?;
    let n = b.element_count()?;
    macro_rules! input {
        ($ty:ty,$kind:ident) => {
            if b.element_type() == FfiBufferType::$kind {
                let data = if n == 0 {
                    &[][..]
                } else {
                    // SAFETY: PJRT owns a dense row-major CPU input of the
                    // checked element type for the duration of this frame.
                    let p = unsafe { b.data() }.cast::<$ty>();
                    if p.is_null() || !p.is_aligned() || n > isize::MAX as usize / size_of::<$ty>()
                    {
                        return Err(invalid("invalid CPU input"));
                    }
                    unsafe { std::slice::from_raw_parts(p, n) }
                };
                return Tensor::from_slice(data, shape, &Device::Cpu).map_err(invalid);
            }
        };
    }
    crate::tensor::for_each_dtype!(input);
    Err(invalid("unsupported CPU input dtype"))
}

fn write(b: FfiBuffer<'_>, x: &Tensor) -> Result<(), FfiError> {
    if b.dimensions()
        .iter()
        .copied()
        .ne(x.dims().iter().map(|&n| n as i64))
        || b.element_count()? != x.elem_count()
    {
        return Err(invalid("CPU result shape mismatch"));
    }
    macro_rules! check {
        ($ty:ty,$kind:ident) => {
            if x.dtype() == crate::DType::$kind && b.element_type() != FfiBufferType::$kind {
                return Err(invalid("CPU result dtype mismatch"));
            }
        };
    }
    crate::tensor::for_each_dtype!(check);
    if x.elem_count() == 0 {
        return Ok(());
    }
    x.contiguous()
        .map_err(invalid)?
        .with_cpu_storage(|s, l| {
            let (start, end) = l
                .contiguous_offsets()
                .ok_or(crate::Error::StorageOutOfBounds)?;
            let width = x.dtype().size_in_bytes();
            let data = &super::bytes(s)[start * width..end * width];
            // SAFETY: the type and dimensions above match the PJRT allocation,
            // and native tensors here own independent storage, including views.
            let dst = unsafe { b.data() }.cast::<u8>();
            if dst.is_null() {
                return Err(crate::Error::StorageOutOfBounds);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
            Ok(())
        })
        .map_err(invalid)
}

impl CpuHandler for Kernel {
    const NAME: &'static str = ir::CPU_KERNEL;
    fn execute(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        if frame.attribute_count() != 1 || frame.attribute_name(0)? != "kernel" {
            return Err(invalid("invalid CPU attributes"));
        }
        let attr = frame.attribute(0)?;
        let (name, params) = attr
            .string()
            .and_then(|s| s.split_once(':'))
            .ok_or_else(|| invalid("missing CPU kernel signature"))?;
        let id = name.parse::<OpId>().map_err(invalid)?;
        let params = ir::unpack(params).map_err(invalid)?;
        let inputs = (0..frame.input_count())
            .map(|i| {
                let FfiInput::Buffer { buffer } = frame.input(i)?;
                read(buffer)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !inputs
            .first()
            .is_some_and(|x| ir::cpu_kernel(id, x.dtype()))
        {
            return Err(invalid("unsupported CPU custom call"));
        }
        let specs = inputs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
        let expected = id.infer(&specs, &params.infer_options()).map_err(invalid)?;
        if expected.tensors.len() != frame.output_count() {
            return Err(invalid("invalid CPU output arity"));
        }
        let def = id
            .primitive()
            .ir
            .ok_or_else(|| invalid("missing CPU definition"))?;
        let outputs = (def.replay)(&inputs.iter().collect::<Vec<_>>(), &params).map_err(invalid)?;
        if outputs.len() != frame.output_count() {
            return Err(invalid("CPU result count mismatch"));
        }
        for (i, x) in outputs.iter().enumerate() {
            let FfiOutput::Buffer { buffer } = frame.output(i)?;
            write(buffer, x)?;
        }
        Ok(())
    }
}
