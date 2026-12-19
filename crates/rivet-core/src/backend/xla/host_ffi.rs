//! Stateless, row-major CPU custom calls for Rivet primitives. The call
//! carries the operation and typed parameters, never a pointer into the JIT.
use crate::{Device, LoweringContext, LoweringPlan, OpId, Tensor, ir};
use half::{bf16, f16};
use rivet_pjrt::PjrtClient;
use rivet_pjrt::ffi::*;

/// One static PJRT trampoline per registered operation. The symbol binds
/// the operation identity, so attributes cannot redirect a callback.
pub(crate) trait HostOp: ir::IrRegistration {
    const OP: OpId;
    const HOST_TARGET: &'static str;
}

#[derive(Clone, Copy, Debug)]
pub struct HostFfiRegistration {
    pub id: OpId,
    pub target: &'static str,
    register: fn(&PjrtClient) -> rivet_pjrt::Result<()>,
}
impl HostFfiRegistration {
    pub(crate) const fn of<Op: HostOp>() -> Self {
        Self {
            id: Op::OP,
            target: Op::HOST_TARGET,
            register: PjrtClient::register_cpu_handler::<HostKernel<Op>>,
        }
    }

    /// Includes dtype-dependent and eager-only handlers in primitive order.
    pub fn all() -> impl Iterator<Item = Self> {
        crate::PRIMITIVES
            .iter()
            .filter_map(|def| def.lowering?.host_ffi)
    }
}

pub(super) fn register(client: &PjrtClient) -> rivet_pjrt::Result<()> {
    for entry in HostFfiRegistration::all() {
        (entry.register)(client)?;
    }
    Ok(())
}

struct HostKernel<Op>(std::marker::PhantomData<Op>);

// The FFI adapter replays typed rules on host scratch space. Nested operations
// must stay inside the callback, including on PJRT worker threads.
thread_local! { static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub(super) fn in_host_call() -> bool {
    ACTIVE.get()
}
#[cfg(test)]
pub(super) fn host_reference<T>(run: impl FnOnce() -> T) -> T {
    let _frame = Frame(ACTIVE.replace(true));
    run()
}
struct Frame(bool);
impl Drop for Frame {
    fn drop(&mut self) {
        ACTIVE.set(self.0);
    }
}

// XLA can run callbacks with flush-to-zero and denormals-are-zero set.
// Restore IEEE gradual underflow while evaluating checked scalar powers.
#[cfg(target_arch = "x86_64")]
struct GradualUnderflow(u32);

#[cfg(target_arch = "x86_64")]
impl GradualUnderflow {
    fn enter() -> Self {
        let mut saved = 0u32;
        // SAFETY: SSE is part of x86-64. Both operands are live u32 slots
        // and we only clear FTZ and DAZ in the thread's current MXCSR.
        unsafe {
            std::arch::asm!("stmxcsr [{}]",in(reg) &mut saved,options(nostack,preserves_flags));
            let ieee = saved & !((1 << 15) | (1 << 6));
            std::arch::asm!("ldmxcsr [{}]",in(reg) &ieee,options(nostack,preserves_flags));
        }
        Self(saved)
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for GradualUnderflow {
    fn drop(&mut self) {
        // SAFETY: restore the unmodified value saved on this worker.
        unsafe {
            std::arch::asm!("ldmxcsr [{}]",in(reg) &self.0,options(nostack,preserves_flags));
        }
    }
}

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
                        return Err(invalid("invalid host input"));
                    }
                    unsafe { std::slice::from_raw_parts(p, n) }
                };
                return Tensor::from_slice(data, shape, &Device::Cpu).map_err(invalid);
            }
        };
    }
    crate::tensor::for_each_dtype!(input);
    Err(invalid("unsupported host input dtype"))
}

fn check_dtype(b: &FfiBuffer<'_>, dtype: crate::DType) -> Result<(), FfiError> {
    macro_rules! check {
        ($ty:ty,$kind:ident) => {
            if dtype == crate::DType::$kind && b.element_type() != FfiBufferType::$kind {
                return Err(invalid("host result dtype mismatch"));
            }
        };
    }
    crate::tensor::for_each_dtype!(check);
    Ok(())
}

fn write(b: FfiBuffer<'_>, x: &Tensor) -> Result<(), FfiError> {
    if b.dimensions()
        .iter()
        .copied()
        .ne(x.dims().iter().map(|&n| n as i64))
        || b.element_count()? != x.elem_count()
    {
        return Err(invalid("host result shape mismatch"));
    }
    check_dtype(&b, x.dtype())?;
    if x.elem_count() == 0 {
        return Ok(());
    }
    x.contiguous()
        .map_err(invalid)?
        .with_host_storage(|s, l| {
            let (start, end) = l
                .contiguous_offsets()
                .ok_or(crate::Error::StorageOutOfBounds)?;
            let width = x.dtype().size_in_bytes();
            let data = &super::bytes(s)[start * width..end * width];
            // SAFETY: the type and dimensions above match the PJRT allocation,
            // and callback inputs own independent storage, including views.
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

impl<Op: HostOp> CpuHandler for HostKernel<Op> {
    const NAME: &'static str = Op::HOST_TARGET;
    fn execute(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        let def = Op::DEFINITION.ok_or_else(|| invalid("missing host definition"))?;
        execute(Op::OP, Self::NAME, def, frame)
    }
}

fn execute(
    id: OpId,
    target: &str,
    def: ir::Definition,
    frame: &FfiCallFrame<'_>,
) -> Result<(), FfiError> {
    if !id.primitive().schema.inputs.accepts(frame.input_count()) || frame.input_count() == 0 {
        return Err(invalid("invalid host input arity"));
    }
    if frame.attribute_count() != 1 || frame.attribute_name(0)? != "params" {
        return Err(invalid("invalid host attributes"));
    }
    let attr = frame.attribute(0)?;
    let params = ir::unpack(
        attr.string()
            .ok_or_else(|| invalid("missing host parameters"))?,
    )
    .map_err(invalid)?;
    let _frame = Frame(ACTIVE.replace(true));
    let inputs = (0..frame.input_count())
        .map(|i| {
            let FfiInput::Buffer { buffer } = frame.input(i)?;
            read(buffer)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ctx = LoweringContext::for_location(Device::Cpu);
    let route = id.primitive().lowering_plan(ctx, inputs[0].dtype(), true);
    if !matches!(route, Some(LoweringPlan::HostFfi(name)) if name == target) {
        return Err(invalid("unsupported host custom call"));
    }
    let specs = inputs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
    let expected = id.infer(&specs, &params.infer_options()).map_err(invalid)?;
    if expected.tensors.len() != frame.output_count() {
        return Err(invalid("invalid host output arity"));
    }
    for (i, spec) in expected.tensors.iter().enumerate() {
        let FfiOutput::Buffer { buffer } = frame.output(i)?;
        if buffer.dimensions().len() != spec.shape.len()
            || spec
                .shape
                .iter()
                .zip(buffer.dimensions())
                .any(|(n, &d)| n.is_some_and(|n| i64::try_from(n) != Ok(d)))
        {
            return Err(invalid("host result shape mismatch"));
        }
        check_dtype(&buffer, spec.dtype)?;
    }
    #[cfg(target_arch = "x86_64")]
    let _gradual = (id == OpId::Powi).then(GradualUnderflow::enter);
    let outputs = (def.replay)(&inputs.iter().collect::<Vec<_>>(), &params)
        .map_err(super::diagnostic::report)?;
    if outputs.len() != frame.output_count() {
        return Err(invalid("host result count mismatch"));
    }
    for (i, x) in outputs.iter().enumerate() {
        let FfiOutput::Buffer { buffer } = frame.output(i)?;
        write(buffer, x)?;
    }
    Ok(())
}
