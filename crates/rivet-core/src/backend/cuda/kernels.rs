//! Typed CUDA kernels and adapters for the public operation registry.
use super::{CudaDevice, CudaRuntime, CudaStorage};
use crate::tensor::ops::typed::{Kernel, KernelSpec};
use crate::tensor::ops::{special, typed};
use crate::{DType, Error, OpId, OpParams, Result, Tensor};
use cubecl::prelude::*;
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
pub(super) use adapter;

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

adapter!(LogicalNot, ([x], OpParams::None, _), x.logical_not());
adapter!(LogicalAnd, ([x, y], OpParams::None, _), x.logical_and(y));
adapter!(LogicalOr, ([x, y], OpParams::None, _), x.logical_or(y));
adapter!(LogicalXor, ([x, y], OpParams::None, _), x.logical_xor(y));
adapter!(IsNan, ([x], OpParams::None, _), x.is_nan());
adapter!(IsInf, ([x], OpParams::None, _), x.is_inf());
adapter!(IsFinite, ([x], OpParams::None, _), x.is_finite());
adapter!(ContainsNan, ([x], OpParams::None, _), x.contains_nan());
adapter!(Any, ([x], OpParams::None, _), x.any());
adapter!(All, ([x], OpParams::None, _), x.all());
adapter!(
    AnyDim,
    ([x], OpParams::DimKeep { dim, keepdim }, _),
    x.any_dim(x.normalize_axis(*dim)?, *keepdim)
);
adapter!(
    AllDim,
    ([x], OpParams::DimKeep { dim, keepdim }, _),
    x.all_dim(x.normalize_axis(*dim)?, *keepdim)
);
