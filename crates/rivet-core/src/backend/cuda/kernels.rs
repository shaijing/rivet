//! Typed CUDA kernels and adapters for the public operation registry.
use super::{CudaDevice, CudaRuntime, CudaStorage};
use crate::tensor::ops::typed::{Kernel, KernelSpec};
use crate::tensor::ops::{special, typed};
use crate::{DType, Error, OpId, OpParams, Result, Tensor};
use cubecl::prelude::*;
use cubek_matmul::{
    definition::{MatmulElems, MatmulGlobalElems, MatmulSetupError},
    launch::{Strategy, launch_ref},
};
use cubek_std::InputBinding;

// Dynamic apply uses the same Tensor methods as direct calls, preserving
// layout sharing for to_device and independent storage for copy_to.

macro_rules! adapter {
    ($id:ident, $args:pat, $result:expr) => {
        impl Kernel<special::$id> for CudaDevice {
            fn run(
                args: <special::$id as KernelSpec>::Args<'_>,
            ) -> <special::$id as KernelSpec>::Return {
                match args {
                    $args => $result,
                    _ => Err(Error::InvalidArgument {
                        op: OpId::$id.name(),
                        reason: "invalid CUDA arguments",
                    }),
                }
            }
        }
    };
}
adapter!(
    Zeros,
    (
        [],
        OpParams::Factory {
            shape,
            dtype,
            device
        }
    ),
    Tensor::zeros(shape, *dtype, device)
);
adapter!(
    Ones,
    (
        [],
        OpParams::Factory {
            shape,
            dtype,
            device
        }
    ),
    Tensor::ones(shape, *dtype, device)
);
adapter!(ZerosLike, ([x], OpParams::None), x.zeros_like());
adapter!(OnesLike, ([x], OpParams::None), x.ones_like());
adapter!(Copy, ([x], OpParams::None, _), x.copy());
adapter!(Contiguous, ([x], OpParams::None, _), x.contiguous());
adapter!(
    ForceContiguous,
    ([x], OpParams::None, _),
    x.force_contiguous()
);
adapter!(Cast, ([x], OpParams::DType(dtype), _), x.to_dtype(*dtype));
adapter!(ToDevice, ([x], OpParams::Device(d), _), x.to_device(d));
adapter!(CopyTo, ([x], OpParams::Device(d), _), x.copy_to(d));
adapter!(
    CopyManyTo,
    (xs, OpParams::Device(d), _),
    xs.iter().map(|x| x.copy_to(d)).collect()
);

impl Kernel<typed::Matmul> for CudaDevice {
    fn run(([lhs, rhs], (), shape): <typed::Matmul as KernelSpec>::Args<'_>) -> Result<Tensor> {
        let ([m, k], [_, n]) = (lhs.dims(), rhs.dims()) else {
            return Err(Error::UnsupportedBackendOperation {
                op: "batched CUDA matmul",
            });
        };
        let (m, k, n) = (*m, *k, *n);
        if m == 0 || n == 0 || k == 0 {
            return Tensor::zeros(shape, lhs.dtype(), lhs.device());
        }
        let a = CudaStorage::dense(lhs)?;
        let b = CudaStorage::dense(rhs)?;
        let out = CudaStorage::empty(a.device.clone(), shape.checked_elem_count()?, a.dtype)?;
        let client = a.client();
        let dtype = match a.dtype {
            DType::F32 => f32::as_type_native_unchecked(),
            DType::F64 => f64::as_type_native_unchecked(),
            DType::F16 => half::f16::as_type_native_unchecked(),
            DType::BF16 => half::bf16::as_type_native_unchecked(),
            dtype => return Err(Error::UnsupportedMatmulDType { dtype }),
        }
        .storage_type();
        let launch = |strategy| {
            let mut elems = MatmulElems::from_globals(&MatmulGlobalElems {
                lhs: dtype,
                rhs: dtype,
                out: dtype,
            });
            launch_ref(
                &strategy,
                &client,
                InputBinding::Normal(a.matrix(m, k), dtype),
                InputBinding::Normal(b.matrix(k, n), dtype),
                out.matrix(m, n),
                &mut elems,
            )
        };
        let strategy = match a.dtype {
            DType::BF16 | DType::F16 => Strategy::SimpleCyclicCmma(Default::default()),
            DType::F64 => Strategy::Naive,
            _ => Strategy::SimpleUnit(Default::default()),
        };
        match launch(strategy) {
            Ok(()) => {}
            Err(MatmulSetupError::Launch(e)) => return Err(Error::Cuda(format!("{e:?}"))),
            Err(_) => launch(Strategy::Naive).map_err(|e| Error::Cuda(format!("{e:?}")))?,
        }
        out.tensor(shape)
    }
}
macro_rules! binary {
    ($op:ident, $name:ident, $symbol:tt) => {
        #[cube(launch)]
        fn $name<T: Numeric>(a: &Array<T>, b: &Array<T>, out: &mut Array<T>) {
            let i = ABSOLUTE_POS;
            if i < out.len() {
                out[i] = a[i] $symbol b[i];
            }
        }

        impl Kernel<typed::$op> for CudaDevice {
            fn run(([x, y], (), (shape, _)): <typed::$op as KernelSpec>::Args<'_>) -> Result<Tensor> {
                let a = CudaStorage::dense(x)?;
                let b = CudaStorage::dense(y)?;
                let out = CudaStorage::empty(a.device.clone(), shape.checked_elem_count()?, a.dtype)?;
                if out.len > 0 {
                    // Unsigned arithmetic preserves wrapping on signed integer overflow.
                    macro_rules! launch {
                        ($elem:ty) => {
                            $name::launch::<$elem, CudaRuntime>(
                                &a.client(), out.grid(), CubeDim::new_1d(256),
                                a.arg(), b.arg(), out.arg(),
                            )
                        };
                    }
                    match a.dtype {
                        DType::U8 => launch!(u8),
                        DType::I16 => launch!(u16),
                        DType::U32 | DType::I32 => launch!(u32),
                        DType::I64 => launch!(u64),
                        DType::BF16 => launch!(half::bf16),
                        DType::F16 => launch!(half::f16),
                        DType::F32 => launch!(f32),
                        DType::F64 => launch!(f64),
                    }
                }
                out.tensor(shape)
            }
        }
    };
}

binary!(Add, add, +);
binary!(Sub, sub, -);
binary!(Mul, mul, *);
binary!(Div, div, /);
