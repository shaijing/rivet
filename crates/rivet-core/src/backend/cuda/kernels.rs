//! Typed CUDA kernels and adapters for the public operation registry.
use super::{CudaDevice, CudaRuntime, CudaStorage};
use crate::primitives;
use crate::tensor::ops::decode::Decode;
use crate::tensor::ops::typed::{Kernel, KernelSpec};
use crate::tensor::ops::{special, typed};
use crate::{DType, Result, Tensor};
use cubecl::prelude::*;
// These adapters run after binding and reuse the typed eager implementation.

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
pub(super) use adapter;

macro_rules! forward {
    ($args:pat => $xs:expr, $params:expr; $($id:ident),+ $(,)?) => {
        $(
            impl Kernel<special::$id> for CudaDevice {
                fn run($args: <special::$id as KernelSpec>::Args<'_>) -> <special::$id as KernelSpec>::Return {
                    Decode::decode::<false>(primitives::$id, $xs, $params)
                }
            }
        )+
    };
}

forward!((xs, params) => &xs, params; Zeros, Ones, ZerosLike, OnesLike);
forward!((xs, params, _) => xs, params;
    Copy, Contiguous, ForceContiguous, Cast, ToDevice,
    CopyTo, CopyManyTo, LogicalNot, LogicalAnd, LogicalOr,
    LogicalXor, IsNan, IsInf, IsFinite, ContainsNan,
    Any, All, AnyDim, AllDim,
);

macro_rules! binary {
    ($op:ident, $scalar:ident, $name:ident, $symbol:tt) => {
        #[cube(launch)]
        fn $name<T: Numeric>(a: &Array<T>, b: &Array<T>, out: &mut Array<T>) {
            let i = ABSOLUTE_POS;
            if i < out.len() {
                let y = if b.len() == 1 { b[0] } else { b[i] };
                out[i] = a[i] $symbol y;
            }
        }

        impl Kernel<typed::$scalar> for CudaDevice {
            fn run(([x], s, plan): <typed::$scalar as KernelSpec>::Args<'_>) -> Result<Tensor> {
                let y = crate::tensor::ops::with_op_scalar!(s, |v| Tensor::from_slice(&[v], (), x.device()))?;
                <Self as Kernel<typed::$op>>::run(([x, &y], (), plan))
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

binary!(Add, AddScalar, add, +);
binary!(Sub, SubScalar, sub, -);
binary!(Mul, MulScalar, mul, *);
binary!(Div, DivScalar, div, /);
