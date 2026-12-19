use crate::tensor::ops::typed::{KernelSpec, TensorOp, execute_on};
use crate::{Device, Result, cpu_kernels::HostCall};

/// Special and internal calls already have validated kernel arguments.
pub(crate) trait Dispatch: KernelSpec {
    fn run(device: &Device, args: Self::Args<'_>) -> Self::Return;
}

// Host helpers are statically bound for callback scratch, factories and
// exclusive writes. They are never a fallback for a failed compilation.
impl<T, Op: KernelSpec<Return = Result<T>> + HostCall> Dispatch for Op {
    fn run(device: &Device, args: Self::Args<'_>) -> Self::Return {
        if !device.is_cpu() {
            return Err(crate::Error::UnsupportedBackendOperation { op: "host kernel" });
        }
        Op::host_call(args)
    }
}
pub(crate) fn execute<'a, Op: TensorOp + HostCall>(
    inputs: Op::Inputs<'a>,
    params: Op::Params<'a>,
) -> Result<Op::Output> {
    if !super::xla::in_cpu_call() || !inputs.as_ref()[0].device().is_cpu() {
        return Err(crate::Error::UnsupportedBackendOperation { op: "host kernel" });
    }
    execute_on::<Op, Op>(inputs, params, crate::cpu_kernels::supported_dtypes(Op::ID))
}

// Concrete primitive calls enter here after transform selection. Keep native
// arguments borrowed, including generators and exclusive destinations.
use crate::tensor::ops::Eager;

pub(crate) trait Execute<I, P>: Eager<I, P> {
    fn execute(self, inputs: I, params: P) -> Result<Self::Output>;
}

impl<Op, I, P> Execute<I, P> for Op
where
    Op: Eager<I, P> + crate::ir::IrRegistration,
    I: crate::tensor::ops::PrimitiveInputs,
    Op::Ir: super::xla::CompileRule<Op, I, P>,
{
    #[inline]
    fn execute(self, inputs: I, params: P) -> Result<Self::Output> {
        use super::xla::CompileRule;
        if let Some(device) = inputs.primary_device()
            && !super::xla::in_cpu_call()
        {
            let location = *device;
            let id = self.id();
            // Host joins only copy logical runs into a single aligned allocation.
            // Decompose einsum so permutations and diagonals remain views.
            if device.is_host_accessible()
                && matches!(
                    id,
                    crate::OpId::Stack
                        | crate::OpId::Cat
                        | crate::OpId::Einsum
                        | crate::OpId::Clamp
                        | crate::OpId::ClampMin
                        | crate::OpId::ClampMax
                )
            {
                return self.eager(inputs, params);
            }
            if super::xla::compiles(id, location) {
                return Op::Ir::compile_and_run(location, self, inputs, params);
            }
            if id == crate::OpId::Multinomial
                || location == crate::Device::Cpu
                    && matches!(
                        id,
                        crate::OpId::AllClose | crate::OpId::ContainsNan | crate::OpId::ArgMaxAbs
                    )
            {
                return self.eager(inputs, params);
            }
            if id.primitive().kind == crate::OpKind::Kernel {
                return Err(crate::Error::UnsupportedBackendOperation { op: id.name() });
            }
        }
        // Metadata, explicit transfers and decompositions
        // retain their typed implementations. Composite children reenter bind.
        self.eager(inputs, params)
    }
}
