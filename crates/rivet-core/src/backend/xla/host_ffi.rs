//! Stateless, row-major CPU custom calls for Rivet primitives. The call
//! carries the operation and typed parameters, never a pointer into the JIT.
use super::buffer::{Slot, dtype};
use crate::{Device, LoweringContext, LoweringPlan, OpId, ir};

use rivet_pjrt::PjrtClient;
use rivet_pjrt::ffi::*;

/// One static PJRT trampoline per registered operation. The symbol binds
/// the operation identity, so attributes cannot redirect a callback.
pub(crate) trait HostOp {
    const OP: OpId;
    const ADAPTER: Option<super::dense::Adapter> = None;
    const HOST_TARGET: &'static str;
}

#[derive(Clone, Copy, Debug)]
pub struct HostFfiRegistration {
    pub id: OpId,
    pub target: &'static str,
    /// Slice adapter selected when the primitive is registered.
    pub(crate) adapter: super::dense::Adapter,
    pub kernel: &'static str,
    register: fn(&PjrtClient) -> rivet_pjrt::Result<()>,
}
impl HostFfiRegistration {
    pub(crate) const fn of<Op: HostOp>() -> Self {
        let adapter = Op::ADAPTER.expect("Host FFI requires a kernel adapter");
        Self {
            adapter,
            id: Op::OP,
            target: Op::HOST_TARGET,
            kernel: adapter.name(),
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

// Only the reference comparison in tests can bypass PJRT.
#[cfg(test)]
thread_local! { static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub(super) fn in_host_call() -> bool {
    #[cfg(test)]
    {
        ACTIVE.get()
    }
    #[cfg(not(test))]
    {
        false
    }
}
#[cfg(test)]
pub(super) fn host_reference<T>(run: impl FnOnce() -> T) -> T {
    let _frame = Frame(ACTIVE.replace(true));
    run()
}
#[cfg(test)]
struct Frame(bool);
#[cfg(test)]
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

impl<Op: HostOp> CpuHandler for HostKernel<Op> {
    const NAME: &'static str = Op::HOST_TARGET;
    fn execute(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        execute(Op::OP, Self::NAME, frame)
    }
}

fn execute(id: OpId, target: &str, frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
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
    let inputs = (0..frame.input_count())
        .map(|i| {
            let FfiInput::Buffer { buffer } = frame.input(i)?;
            Ok(buffer)
        })
        .collect::<Result<Vec<_>, FfiError>>()?;
    let ctx = LoweringContext::for_location(Device::Cpu);
    let route = id.primitive().lowering_plan(ctx, dtype(&inputs[0])?, true);
    if !matches!(route, Some(LoweringPlan::HostFfi(name)) if name == target) {
        return Err(invalid("unsupported host custom call"));
    }
    let outputs = (0..frame.output_count())
        .map(|i| {
            let FfiOutput::Buffer { buffer } = frame.output(i)?;
            Ok(buffer)
        })
        .collect::<Result<Vec<_>, FfiError>>()?;
    let ins = inputs
        .iter()
        .map(Slot::new)
        .collect::<Result<Vec<_>, _>>()?;
    let mut outs = outputs
        .iter()
        .map(Slot::new)
        .collect::<Result<Vec<_>, _>>()?;
    let specs = ins
        .iter()
        .map(|b| crate::TensorSpec::new(b.shape().to_vec(), b.kind(), Device::Cpu))
        .collect::<Vec<_>>();
    let expected = id.infer(&specs, &params.infer_options()).map_err(invalid)?;
    if expected.tensors.len() != frame.output_count() {
        return Err(invalid("invalid host output arity"));
    }
    for (slot, spec) in outs.iter().zip(&expected.tensors) {
        if slot.shape().len() != spec.shape.len()
            || spec
                .shape
                .iter()
                .zip(slot.shape())
                .any(|(n, &d)| n.is_some_and(|n| n != d))
        {
            return Err(invalid("host result shape mismatch"));
        }
        if slot.kind() != spec.dtype {
            return Err(invalid("host result dtype mismatch"));
        }
    }
    #[cfg(target_arch = "x86_64")]
    let _gradual = (id == OpId::Powi).then(GradualUnderflow::enter);
    for (i, b) in outs.iter().enumerate() {
        let r = b.range();
        for other in ins.iter().chain(&outs[..i]) {
            let s = other.range();
            if !r.is_empty() && !s.is_empty() && r.start < s.end && s.start < r.end {
                return Err(invalid("overlapping host buffers"));
            }
        }
    }
    // SAFETY: all CPU inputs are initialized. Every checked output
    // range is disjoint from all inputs and all other outputs.
    let x = ins
        .iter()
        .zip(&specs)
        .map(|(b, spec)| {
            Ok(super::dense::Input {
                spec,
                data: unsafe { b.read()? },
            })
        })
        .collect::<Result<Vec<_>, FfiError>>()?;
    let mut y = outs
        .iter_mut()
        .map(|b| {
            // SAFETY: the range validation above includes earlier result slots.
            let (dims, data) = unsafe { b.write()? };
            Ok(super::dense::Output { dims, data })
        })
        .collect::<Result<Vec<_>, FfiError>>()?;
    super::dense::run(id, &params, &x, &mut y).map_err(super::diagnostic::report)
}
