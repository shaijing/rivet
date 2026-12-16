//! CPU capabilities in OpId order. The frontend owns operation identity.
use super::{
    device,
    dispatch::{CpuKernel, KernelDispatch},
    kernels, storage,
};
use crate::backend::KernelDef;
use crate::{DType, DType::*, OpId, OpKind};

pub(super) const INTEGERS: &[DType] = &[U8, U32, I16, I32, I64];
pub(super) const FLOATS: &[DType] = &[BF16, F16, F32, F64];
pub(super) const ALL: &[DType] = &[U8, U32, I16, I32, I64, BF16, F16, F32, F64];
pub(super) const MASK: &[DType] = &[U8];
pub(super) const F32_F64: &[DType] = &[F32, F64];

macro_rules! cpu_kernels {
    (@dispatch $id:ident Factory) => {K::Factory(crate::backend::native::dispatch::stateful::FactoryKernel::$id)};
    (@dispatch $id:ident Exclusive) => {K::Exclusive(crate::backend::native::dispatch::stateful::ExclusiveKernel::$id)};
    (@dispatch $id:ident Structured) => {K::Structured(crate::backend::native::dispatch::structured::StructuredKernel::$id)};
    (@dispatch $id:ident) => { K::Typed };
    (@dispatch $id:ident BinaryScalar($op:ident)) => { K::BinaryScalar(crate::BinaryOp::$op) };
    (@dispatch $id:ident CompareScalar($op:ident)) => { K::CompareScalar(crate::CmpOp::$op) };
    (@dispatch $id:ident Scan($op:ident)) => { K::Scan(crate::tensor::ops::Scan::$op) };
    (@dispatch $id:ident Elementwise) => {K::Elementwise(crate::tensor::ops::ElementwiseOp::$id)};
    (@dispatch $id:ident Pair) => {K::Pair(crate::tensor::ops::Pair::$id)};
    (@dispatch $id:ident BinaryOp) => {K::BinaryOp(crate::BinaryOp::$id)};
    (@dispatch $id:ident UnaryOp) => {K::UnaryOp(crate::UnaryOp::$id)};
    (@dispatch $id:ident CmpOp) => {K::CmpOp(crate::CmpOp::$id)};
    (@dispatch $id:ident $kind:ident) => { K::$kind };
    ($name:ident; $($types:ident => [$($id:ident $(: $kind:ident $(($op:ident))?)?),+ $(,)?]),+ $(,)?) => {
        pub(super) const $name: &[crate::backend::native::registry::Registration] = &[
            $($(crate::backend::native::registry::Registration {
                definition: crate::backend::KernelDef::new(
                    crate::OpId::$id, crate::backend::native::registry::$types,
                ),
                dispatch: {
                    use crate::backend::native::dispatch::KernelDispatch as K;
                    cpu_kernels!(@dispatch $id $($kind $(($op))?)?)
                },
            },)+)+
        ];
    };
}

// These operations currently use typed tensor methods over native storage.
cpu_kernels! { TENSOR_METHODS;
    ALL => [
        PadSequence, MaskedSum, MaskedMean, Histogram, UniqueWithCounts, Tril, Triu,
        Cross, ToMask,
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
        Mv | Einsum | UpsampleBilinear2d | BroadcastPow | Atan2Scalar | HypotScalar
        | TensordotAxes => Some(FLOATS),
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

pub(super) struct Registration {
    pub(super) definition: KernelDef,
    pub(super) dispatch: KernelDispatch,
}

const COUNT: usize = OpId::ALL.len();

// Both projections are populated together and checked against OP_DEFS at compile time.
struct Registry {
    definitions: [Option<KernelDef>; COUNT],
    selectors: [KernelDispatch; COUNT],
}

const fn register(table: &mut Registry, group: &[Registration]) {
    let mut i = 0;
    while i < group.len() {
        let entry = &group[i];
        let slot = entry.definition.id as usize;
        assert!(table.definitions[slot].is_none(), "duplicate CPU kernel");
        table.definitions[slot] = Some(entry.definition);
        table.selectors[slot] = entry.dispatch;
        i += 1;
    }
}

const REGISTRY: Registry = {
    let mut table = Registry {
        definitions: [None; COUNT],
        selectors: [KernelDispatch::Typed; COUNT],
    };
    register(&mut table, device::KERNELS);
    register(&mut table, storage::KERNELS);
    register(&mut table, TENSOR_METHODS);
    let mut i = 0;
    while i < kernels::FAMILIES.len() {
        register(&mut table, kernels::FAMILIES[i]);
        i += 1;
    }
    let mut i = 0;
    while i < COUNT {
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
        if table.definitions[i].is_some() {
            assert!(
                matches!(kind, OpKind::Factory)
                    == matches!(table.selectors[i], KernelDispatch::Factory(_))
            );
            assert!(
                matches!(kind, OpKind::InPlace)
                    == matches!(table.selectors[i], KernelDispatch::Exclusive(_))
            );
        }
        if matches!(
            id.definition().family,
            OpFamily::Elementwise
                | OpFamily::Numerics
                | OpFamily::Reductions
                | OpFamily::Spectral
                | OpFamily::Spatial
                | OpFamily::Join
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
        assert!(
            direct != matches!(table.selectors[i], KernelDispatch::Typed),
            "mismatched CPU execution signature"
        );
        assert!(
            table.definitions[i].is_some() != matches!(kind, OpKind::View | OpKind::Composite),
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

/// Direct CPU capabilities in OpId order. Views and composites have no entry.
pub static CPU_KERNELS: [Option<KernelDef>; COUNT] = REGISTRY.definitions;
static SELECTORS: [KernelDispatch; COUNT] = REGISTRY.selectors;

pub(crate) fn execution_kernel(id: OpId) -> Option<CpuKernel> {
    let dispatch = SELECTORS[id as usize];
    if matches!(dispatch, KernelDispatch::Typed) {
        return None;
    }
    let definition = CPU_KERNELS[id as usize].as_ref()?;
    Some(CpuKernel {
        definition,
        dispatch,
    })
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::KernelExecutor;

    #[test]
    fn direct_executors_use_the_published_definitions() {
        for &id in OpId::ALL {
            let executor = execution_kernel(id);
            assert_eq!(
                executor.is_some(),
                id.definition().uses_kernel_dispatch(),
                "{id}"
            );
            if let Some(kernel) = executor {
                let definition = CPU_KERNELS[id as usize]
                    .as_ref()
                    .expect("missing definition");
                assert!(std::ptr::eq(kernel.definition, definition), "{id}");
                for &dtype in ALL {
                    assert_eq!(kernel.supports(dtype), definition.supports(dtype), "{id}");
                }
            }
        }
    }
}
