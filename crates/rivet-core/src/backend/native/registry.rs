//! CPU capabilities in OpId order. The frontend owns operation identity.
use super::{device, kernels, storage};
use crate::backend::KernelDef;
use crate::{DType, DType::*, OpId, OpKind};

pub(super) const INTEGERS: &[DType] = &[U8, U32, I16, I32, I64];
pub(super) const FLOATS: &[DType] = &[BF16, F16, F32, F64];
pub(super) const ALL: &[DType] = &[U8, U32, I16, I32, I64, BF16, F16, F32, F64];
pub(super) const MASK: &[DType] = &[U8];
pub(super) const F32_F64: &[DType] = &[F32, F64];

macro_rules! cpu_kernels {
    (@dispatch $id:ident Factory) => {crate::backend::KernelDispatch::Factory(crate::backend::stateful::FactoryKernel::$id)};
    (@dispatch $id:ident Exclusive) => {crate::backend::KernelDispatch::Exclusive(crate::backend::stateful::ExclusiveKernel::$id)};
    (@dispatch $id:ident Structured) => {crate::backend::KernelDispatch::Structured(crate::backend::structured::StructuredKernel::$id)};
    (@dispatch $id:ident) => { crate::backend::KernelDispatch::Typed };
    (@dispatch $id:ident BinaryScalar($op:ident)) => { crate::backend::KernelDispatch::BinaryScalar(crate::BinaryOp::$op) };
    (@dispatch $id:ident CompareScalar($op:ident)) => { crate::backend::KernelDispatch::CompareScalar(crate::CmpOp::$op) };
    (@dispatch $id:ident Scan($op:ident)) => { crate::backend::KernelDispatch::Scan(crate::tensor::ops::Scan::$op) };
    (@dispatch $id:ident Elementwise) => {crate::backend::KernelDispatch::Elementwise(crate::tensor::ops::ElementwiseOp::$id)};
    (@dispatch $id:ident Pair) => {crate::backend::KernelDispatch::Pair(crate::tensor::ops::Pair::$id)};
    (@dispatch $id:ident BinaryOp) => {crate::backend::KernelDispatch::BinaryOp(crate::BinaryOp::$id)};
    (@dispatch $id:ident UnaryOp) => {crate::backend::KernelDispatch::UnaryOp(crate::UnaryOp::$id)};
    (@dispatch $id:ident CmpOp) => {crate::backend::KernelDispatch::CmpOp(crate::CmpOp::$id)};
    (@dispatch $id:ident $kind:ident) => { crate::backend::KernelDispatch::$kind };
    ($name:ident; $($types:ident => [$($id:ident $(: $kind:ident $(($op:ident))?)?),+ $(,)?]),+ $(,)?) => {
        pub(super) const $name: &[crate::backend::KernelDef] = &[
            $($(crate::backend::KernelDef {
                id: crate::OpId::$id,
                dtypes: crate::backend::native::registry::$types,
                dispatch: cpu_kernels!(@dispatch $id $($kind $(($op))?)?),
            },)+)+
        ];
    };
}

// These operations currently use typed tensor methods over native storage.
cpu_kernels! { TENSOR_METHODS;
    ALL => [
        PadSequence, MaskedSum, MaskedMean, Histogram, UniqueWithCounts, Tril, Triu,
        Cross, ToMask, Cat, Stack,
    ],
    INTEGERS => [
        LengthsToMask, BinCount,
    ],
    FLOATS => [
        VectorNorm, Normalize, CosineSimilarity, Cov, Quantize, QuantizeDynamic,
    ],
    MASK => [
        Dequantize,
    ],
}

// Composites have a data dtype contract but no standalone CPU kernel.
#[deny(unreachable_patterns)]
const fn composite_dtypes(op: OpId) -> Option<&'static [DType]> {
    use OpId::*;
    match op {
        Mv | Einsum | UpsampleBilinear2d | BroadcastPow | BroadcastMatmul | Atan2Scalar
        | HypotScalar | TensordotAxes => Some(FLOATS),
        Clamp | ClampMin | ClampMax | Square | Round | Nonzero | Take | RepeatDim
        | RepeatInterleave | Roll | RollDims | AdvancedIndex | CartesianGrid | Categorical
        | Diag | Trace | UpsampleNearest1d | UpsampleNearest2d | RdivScalar | RsubScalar
        | PowiScalar | RemainderScalar | FmodScalar | FloorDivideScalar | BroadcastAdd
        | BroadcastSub | BroadcastMul | BroadcastDiv | BroadcastMinimum | BroadcastMaximum
        | Repeat | Slice | Flatten | FlattenAll | FlattenFrom | FlattenTo | Reshape
        | ReshapeInfer | SliceScatter0 => Some(ALL),
        BitwiseAndScalar
        | BitwiseOrScalar
        | BitwiseXorScalar
        | BitwiseLeftShiftScalar
        | BitwiseRightShiftScalar => Some(INTEGERS),
        _ => None,
    }
}

type Table = [Option<KernelDef>; OpId::ALL.len()];

const fn register(table: &mut Table, group: &[KernelDef]) {
    let mut i = 0;
    while i < group.len() {
        let kernel = group[i];
        let slot = &mut table[kernel.id as usize];
        assert!(slot.is_none(), "duplicate CPU kernel");
        *slot = Some(kernel);
        i += 1;
    }
}

/// Direct CPU implementations indexed by OpId. An empty slot can still
/// describe a supported view or composite. Use Device::supports for those.
pub static CPU_KERNELS: [Option<KernelDef>; OpId::ALL.len()] = {
    let mut table = [None; OpId::ALL.len()];
    register(&mut table, device::KERNELS);
    register(&mut table, storage::KERNELS);
    register(&mut table, TENSOR_METHODS);
    let mut i = 0;
    while i < kernels::FAMILIES.len() {
        register(&mut table, kernels::FAMILIES[i]);
        i += 1;
    }
    let mut i = 0;
    while i < table.len() {
        let id = OpId::ALL[i];
        let kind = id.definition().kind;
        let direct = id.definition().uses_kernel_dispatch();
        use crate::OpFamily;
        assert!(
            matches!(kind, OpKind::InPlace) == id.definition().can_apply_exclusive(),
            "invalid exclusive signature"
        );
        if matches!(kind, OpKind::View | OpKind::Composite | OpKind::Factory) {
            assert!(
                id.definition().can_apply(),
                "missing shared execution signature"
            );
        }
        if let Some(kernel) = table[i] {
            assert!(
                matches!(kind, OpKind::Factory)
                    == matches!(kernel.dispatch, crate::backend::KernelDispatch::Factory(_))
            );
            assert!(
                matches!(kind, OpKind::InPlace)
                    == matches!(
                        kernel.dispatch,
                        crate::backend::KernelDispatch::Exclusive(_)
                    )
            );
        }
        if matches!(
            id.definition().family,
            OpFamily::Elementwise
                | OpFamily::Numerics
                | OpFamily::Reductions
                | OpFamily::Spectral
                | OpFamily::Spatial
                | OpFamily::Matmul
                | OpFamily::Linalg
        ) && !matches!(kind, OpKind::InPlace)
        {
            assert!(
                id.definition().can_apply(),
                "missing math execution signature"
            );
            assert!(
                direct || matches!(kind, OpKind::Composite),
                "math kernel bypasses dispatch"
            );
        }
        if let Some(kernel) = table[i] {
            assert!(
                direct != matches!(kernel.dispatch, crate::backend::KernelDispatch::Typed),
                "mismatched CPU execution signature"
            );
        } else {
            assert!(!direct, "missing CPU dispatch target");
        }
        assert!(
            table[i].is_some() != matches!(kind, OpKind::View | OpKind::Composite),
            "missing or misplaced CPU kernel"
        );
        assert!(
            composite_dtypes(id).is_some() == matches!(kind, OpKind::Composite),
            "missing or misplaced CPU composite"
        );
        i += 1;
    }
    table
};

pub(super) fn supported_dtypes(op: OpId) -> &'static [DType] {
    if let Some(kernel) = &CPU_KERNELS[op as usize] {
        return kernel.dtypes;
    }
    match op.definition().kind {
        OpKind::View => ALL,
        OpKind::Composite => composite_dtypes(op).unwrap_or_default(),
        _ => &[],
    }
}
