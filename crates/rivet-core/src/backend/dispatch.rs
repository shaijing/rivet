//! Select a device once and invoke its statically bound kernel.
#[cfg(feature = "cuda")]
use crate::CudaDevice;
use crate::tensor::ops::typed::{Kernel, KernelSpec, SupportedDTypes, TensorOp};
use crate::{CpuDevice, Device, Result, backend::EagerDevice};

/// Special and internal calls already have validated kernel arguments.
pub(crate) trait Dispatch: KernelSpec {
    fn run(device: &Device, args: Self::Args<'_>) -> Self::Return;
}

// Generate both sets of bounds from the same list of enabled backends.
// The typed entry point keeps validation and execution on the same device.
macro_rules! devices {
    ($($variant:pat => $backend:ty),+ $(,)?) => {
        impl<T, Op: KernelSpec<Return = Result<T>>> Dispatch for Op
        where
            $($backend: Kernel<Op>,)+
        {
            #[inline]
            fn run(device: &Device, args: Self::Args<'_>) -> Self::Return {
                match device.eager()? {
                    $($variant => <$backend as Kernel<Op>>::run(args),)+
                }
            }
        }

        #[inline]
        pub(crate) fn execute<'a, Op: TensorOp>(
            inputs: Op::Inputs<'a>,
            params: Op::Params<'a>,
        ) -> Result<Op::Output>
        where
            $($backend: Kernel<Op> + SupportedDTypes<Op>,)+
        {
            match inputs.as_ref()[0].device().eager()? {
                $($variant => crate::tensor::ops::typed::execute_on::<Op, $backend>(inputs, params),)+
            }
        }
    };
}

#[cfg(not(feature = "cuda"))]
devices!(EagerDevice::Cpu => CpuDevice);
#[cfg(feature = "cuda")]
devices!(EagerDevice::Cpu => CpuDevice, EagerDevice::Cuda(_) => CudaDevice);

// CPU bindings are exhaustive. Sparse backends generate missing implementations
// when an operation marker is declared, including generic internal primitives.
macro_rules! bind {
    ($($spec:tt)*) => {
        #[cfg(feature = "cuda")]
        $crate::backend::cuda::bind!($($spec)*);
    };
}
pub(crate) use bind;

// Concrete primitive calls enter here after transform selection. Keep native
// arguments borrowed, including generators and exclusive destinations.
use crate::tensor::ops::Eager;

pub(crate) trait Execute<I, P>: Eager<I, P> {
    fn execute(self, inputs: I, params: P) -> Result<Self::Output>;
}

#[cfg(not(feature = "xla"))]
impl<Op: Eager<I, P>, I, P> Execute<I, P> for Op {
    #[inline]
    fn execute(self, inputs: I, params: P) -> Result<Self::Output> {
        self.eager(inputs, params)
    }
}

#[cfg(feature = "xla")]
impl<Op, I, P> Execute<I, P> for Op
where
    Op: Eager<I, P> + crate::ir::IrRegistration,
    I: crate::tensor::ops::PrimitiveInputs,
    Op::Ir: super::xla::CompileRule<Op, I, P>,
{
    #[inline]
    fn execute(self, inputs: I, params: P) -> Result<Self::Output> {
        use super::xla::CompileRule;
        if let Some(Device::Xla(location)) = inputs.primary_device() {
            let id = self.id();
            if super::xla::compiles(id, *location) {
                return Op::Ir::compile_and_run(*location, self, inputs, params);
            }
            if *location == crate::DeviceLocation::Cpu
                && matches!(
                    id,
                    crate::OpId::Multinomial
                        | crate::OpId::AllClose
                        | crate::OpId::ContainsNan
                        | crate::OpId::ArgMaxAbs
                )
            {
                return self.eager(inputs, params);
            }
            if id.primitive().kind == crate::OpKind::Kernel {
                return Err(crate::Error::UnsupportedBackendOperation { op: id.name() });
            }
        }
        // Native kernels, metadata, explicit transfers and decompositions
        // retain their typed implementations. Composite children reenter bind.
        self.eager(inputs, params)
    }
}
