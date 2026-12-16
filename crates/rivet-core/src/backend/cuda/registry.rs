//! Capability metadata and static CUDA kernel bindings.
use crate::{DType, KernelDef, KernelSignature, OpId, OpKind};

use super::ALL;
use DType::*;
pub(crate) const INT: &[DType] = &[U8, U32, I16, I32, I64];
pub(crate) const MASK: &[DType] = &[U8];
pub(crate) const FLOAT: &[DType] = &[BF16, F16, F32, F64];

// Registered operations have a concrete CUDA implementation. Every other operation
// gets a typed error implementation and stays out of the capability table.
macro_rules! cuda_kernels {
    ($($id:ident: $kind:ident($types:ident)),+ $(,)?) => {
        static KERNELS: [Option<KernelDef>; OpId::ALL.len()] = {
            let mut table = [None; OpId::ALL.len()];
            $(
                let id = OpId::$id;
                assert!(table[id as usize].is_none(), "duplicate CUDA binding");
                assert!(!$types.is_empty(), "empty CUDA dtype list");
                assert!(id.definition().accepts_signature(KernelSignature::$kind));
                table[id as usize] = Some(KernelDef::new(id, $types, KernelSignature::$kind));
            )+
            table
        };

        macro_rules! bind {
            $(($id) => {
                $crate::backend::cuda::dtypes!($id, $crate::backend::cuda::$types);
            };)+
            ($other:ident) => {
                $crate::backend::cuda::dtypes!($other, &[]);
                $crate::backend::cuda::unsupported!($other [], $crate::OpId::$other.name());
            };
            (@primitive Classify [], classify) => {};
            (@primitive Logical [], logical) => {};
            (@primitive ContainsNan [], contains_nan) => {};
            (@primitive ReduceTruth [], reduce_truth) => {};
            (@primitive $op:ident $generic:tt, $name:ident) => {
                $crate::backend::cuda::unsupported!($op $generic, stringify!($name));
            };
        }
        pub(crate) use bind;
    };
}

macro_rules! dtypes {
    ($op:ident, $types:expr) => {
        impl $crate::tensor::ops::typed::SupportedDTypes<$op> for $crate::CudaDevice {
            const DTYPES: &'static [$crate::DType] = $types;
        }
    };
}
macro_rules! unsupported {
    ($op:ident [$($ty:ident: $bound:path)?], $name:expr) => {
        impl $(<$ty: $bound>)? $crate::tensor::ops::typed::Kernel<$op $(<$ty>)?> for $crate::CudaDevice {
            #[inline]
            fn run(_: <$op $(<$ty>)? as $crate::tensor::ops::typed::KernelSpec>::Args<'_>)
                -> <$op $(<$ty>)? as $crate::tensor::ops::typed::KernelSpec>::Return {
                Err($crate::Error::UnsupportedBackendOperation { op: $name })
            }
        }
    };
}
pub(crate) use {dtypes, unsupported};

pub(super) fn kernel(op: OpId) -> Option<&'static KernelDef> {
    KERNELS[op as usize].as_ref()
}

cuda_kernels! {
    // Point
    Neg: Point(ALL), Abs: Point(ALL), Sign: Point(ALL), Floor: Point(ALL), Ceil: Point(ALL),
    Trunc: Point(ALL), Relu: Point(ALL), WhereCond: Point(ALL), Eq: Point(ALL),
    EqScalar: Point(ALL), Ne: Point(ALL), NeScalar: Point(ALL), Lt: Point(ALL),
    LtScalar: Point(ALL), Gt: Point(ALL), GtScalar: Point(ALL), Le: Point(ALL),
    LeScalar: Point(ALL), Ge: Point(ALL), GeScalar: Point(ALL), Minimum: Point(ALL),
    MinimumScalar: Point(ALL), Maximum: Point(ALL), MaximumScalar: Point(ALL),
    AddScalar: Point(ALL), SubScalar: Point(ALL), MulScalar: Point(ALL), Affine: Point(ALL),
    Add: Point(ALL), Sub: Point(ALL), Mul: Point(ALL),
    Exp: Point(FLOAT), Log: Point(FLOAT), Log1p: Point(FLOAT), Sqrt: Point(FLOAT),
    Recip: Point(FLOAT), Rsqrt: Point(FLOAT), Sin: Point(FLOAT), Cos: Point(FLOAT),
    Tan: Point(FLOAT), Asin: Point(FLOAT), Acos: Point(FLOAT), Atan: Point(FLOAT),
    Sinh: Point(FLOAT), Cosh: Point(FLOAT), Tanh: Point(FLOAT), Asinh: Point(FLOAT),
    Acosh: Point(FLOAT), Atanh: Point(FLOAT), Erf: Point(FLOAT), Deg2Rad: Point(FLOAT),
    Rad2Deg: Point(FLOAT), Sigmoid: Point(FLOAT), Silu: Point(FLOAT), Gelu: Point(FLOAT),
    GeluErf: Point(FLOAT), Softplus: Point(FLOAT), DivScalar: Point(FLOAT), Pow: Point(FLOAT),
    Hypot: Point(FLOAT), Atan2: Point(FLOAT), Powf: Point(FLOAT), LeakyRelu: Point(FLOAT),
    Elu: Point(FLOAT), Expm1: Point(FLOAT), Div: Point(FLOAT),
    BitwiseAnd: Point(INT), BitwiseOr: Point(INT), BitwiseXor: Point(INT),
    BitwiseNot: Point(INT),
    // Axis
    Cumsum: Axis(ALL), Cumprod: Axis(ALL),
    Softmax: Axis(FLOAT), LogSoftmax: Axis(FLOAT), MaskedSoftmax: Axis(FLOAT),
    // Reduction
    Sum: Reduction(ALL), SumKeepdim: Reduction(ALL), SumDims: Reduction(ALL),
    SumAll: Reduction(ALL), Prod: Reduction(ALL), ProdKeepdim: Reduction(ALL),
    ProdDims: Reduction(ALL), ProdAll: Reduction(ALL), Min: Reduction(ALL),
    MinKeepdim: Reduction(ALL), MinDims: Reduction(ALL), MinAll: Reduction(ALL),
    Max: Reduction(ALL), MaxKeepdim: Reduction(ALL), MaxDims: Reduction(ALL),
    MaxAll: Reduction(ALL), ArgMin: Reduction(ALL), ArgMinKeepdim: Reduction(ALL),
    ArgMax: Reduction(ALL), ArgMaxKeepdim: Reduction(ALL),
    Mean: Reduction(FLOAT), MeanKeepdim: Reduction(FLOAT), MeanDims: Reduction(FLOAT),
    MeanAll: Reduction(FLOAT), Var: Reduction(FLOAT), VarKeepdim: Reduction(FLOAT),
    VarDims: Reduction(FLOAT), VarWithCorrection: Reduction(FLOAT), VarMean: Reduction(FLOAT),
    VarMeanDims: Reduction(FLOAT), Std: Reduction(FLOAT), StdKeepdim: Reduction(FLOAT),
    StdDims: Reduction(FLOAT), StdWithCorrection: Reduction(FLOAT), StdMean: Reduction(FLOAT),
    StdMeanDims: Reduction(FLOAT), LogSumExp: Reduction(FLOAT), LogSumExpDims: Reduction(FLOAT),
    LogSumExpKeepdim: Reduction(FLOAT),
    // Structured
    IsNan: Structured(ALL), IsInf: Structured(ALL), IsFinite: Structured(ALL),
    ContainsNan: Structured(ALL), Copy: Structured(ALL), Cast: Structured(ALL),
    CopyManyTo: Structured(ALL), Contiguous: Structured(ALL), ForceContiguous: Structured(ALL),
    ToDevice: Structured(ALL), CopyTo: Structured(ALL),
    BroadcastMatmul: Structured(FLOAT), Norm: Structured(FLOAT), NormL1: Structured(FLOAT),
    Dot: Structured(FLOAT), Outer: Structured(FLOAT), Addmm: Structured(FLOAT),
    Addmv: Structured(FLOAT), Addr: Structured(FLOAT), Gram: Structured(FLOAT),
    MatrixCopy: Structured(FLOAT), Baddbmm: Structured(FLOAT), Addbmm: Structured(FLOAT),
    BatchMv: Structured(FLOAT), BatchAddmv: Structured(FLOAT), Matmul: Structured(FLOAT),
    LogicalNot: Structured(MASK), LogicalAnd: Structured(MASK), LogicalOr: Structured(MASK),
    LogicalXor: Structured(MASK), Any: Structured(MASK), All: Structured(MASK),
    AnyDim: Structured(MASK), AllDim: Structured(MASK),
    // Join
    Cat: Join(ALL), Stack: Join(ALL),
    // Factory
    Zeros: Factory(ALL), Ones: Factory(ALL), ZerosLike: Factory(ALL), OnesLike: Factory(ALL),
}

pub(super) fn supported_dtypes(op: OpId) -> &'static [DType] {
    use OpId::*;
    match op {
        Mv | BroadcastPow | BroadcastDiv => FLOAT,
        Square | Clamp | ClampMin | ClampMax | BroadcastMinimum | BroadcastMaximum
        | BroadcastAdd | BroadcastSub | BroadcastMul | Reshape | ReshapeInfer | Flatten
        | FlattenAll | FlattenFrom | FlattenTo => ALL,
        _ if matches!(op.definition().kind, OpKind::View) => ALL,
        _ => kernel(op).map_or(&[], |k| k.dtypes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::ops::typed::{Kernel, KernelSpec, SupportedDTypes};
    use crate::tensor::ops::{primitive, special, typed};
    use crate::{CpuDevice, CudaDevice, Device, Error, Generator, OpParams, Result, Tensor};

    // These checks need the CUDA feature, but no CUDA context or allocation.
    fn check_contract<Op: KernelSpec>(id: OpId)
    where
        CpuDevice: Kernel<Op> + SupportedDTypes<Op>,
        CudaDevice: Kernel<Op> + SupportedDTypes<Op>,
    {
        assert_eq!(
            <CpuDevice as SupportedDTypes<Op>>::DTYPES,
            Device::Cpu.supported_dtypes(id)
        );
        assert_eq!(
            <CudaDevice as SupportedDTypes<Op>>::DTYPES,
            Device::Cuda(0).supported_dtypes(id)
        );
    }

    #[test]
    fn device_contracts_match_capabilities() {
        check_contract::<typed::Matmul>(OpId::Matmul);
        check_contract::<typed::Add>(OpId::Add);
        check_contract::<typed::RoundTo>(OpId::RoundTo);
        check_contract::<special::Ones>(OpId::Ones);
        check_contract::<special::CopyManyTo>(OpId::CopyManyTo);
        check_contract::<special::Svd>(OpId::Svd);
        check_contract::<special::RandLike>(OpId::RandLike);
        check_contract::<special::Swap>(OpId::Swap);

        for &id in OpId::ALL {
            if let Some(k) = kernel(id) {
                assert_eq!(k.id, id);
                assert!(k.function_bound);
                assert!(!k.dtypes.is_empty());
                assert_eq!(k.dtypes, supported_dtypes(id));
            } else if id.definition().uses_kernel_dispatch() {
                assert!(supported_dtypes(id).is_empty(), "{id}");
            }
        }
    }

    #[test]
    fn missing_bindings_reject_calls_without_consuming_inputs() -> Result<()> {
        let x = Tensor::ones(2, F32, &Device::Cpu)?;
        let mut rng = Generator::new(13);
        let before = rng.state();
        assert!(matches!(
            special::random::<special::RandLike>(
                &Device::Cuda(0),
                &[&x],
                &OpParams::None,
                &mut rng
            ),
            Err(Error::UnsupportedBackendOperation { op: "rand_like" })
        ));
        assert_eq!(before, rng.state());
        assert!(matches!(
            <CudaDevice as Kernel<typed::RoundTo>>::run(([&x], 0, (x.shape().clone(), F32))),
            Err(Error::UnsupportedBackendOperation { op: "round_to" })
        ));
        let offsets =
            std::iter::once_with(|| -> Result<usize> { panic!("unexpected iterator access") });
        assert!(matches!(
            <CudaDevice as Kernel<primitive::Select<_>>>::run((&x, offsets, 1.into())),
            Err(Error::UnsupportedBackendOperation { op: "select" })
        ));
        Ok(())
    }
}
