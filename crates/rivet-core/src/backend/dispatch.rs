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
