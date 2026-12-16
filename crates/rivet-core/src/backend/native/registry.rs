//! CPU capabilities in OpId order. The frontend owns operation identity.
use super::{
    dispatch::{CpuKernel, KernelFn},
    kernels, storage,
};
use crate::backend::KernelDef;
use crate::{DType, DType::*, OpId, OpKind};

pub(super) const INTEGERS: &[DType] = &[U8, U32, I16, I32, I64];
pub(super) const FLOATS: &[DType] = &[BF16, F16, F32, F64];
pub(super) const ALL: &[DType] = &[U8, U32, I16, I32, I64, BF16, F16, F32, F64];
pub(super) const MASK: &[DType] = &[U8];
pub(super) const F32_F64: &[DType] = &[F32, F64];

pub(super) fn invalid_params(id: OpId) -> crate::Error {
    crate::Error::InvalidArgument {
        op: id.name(),
        reason: "incompatible operation parameters or operand access",
    }
}

// Use Op: Signature(function) to bind a typed implementation in its family.
macro_rules! cpu_kernels {
    // A non-capturing closure coerces to StructuredKernelFn at compile time.
    (@bind $key:ident Structured(|$xs:pat_param, $params:pat, $shape:ident $(, $id:ident)?| $body:expr)) => {
        crate::backend::native::dispatch::KernelFn::Structured(|inputs, params, expected| {
            let op = crate::OpId::$key;
            $(let $id = op;)?
            let $shape = || expected.tensors.first()
                .and_then(|t| t.concrete())
                .map(|t| t.shape)
                .ok_or(crate::Error::InvalidArgument {
                    op: op.name(),
                    reason: "expected a concrete output",
                });
            match (inputs, params) {
                ($xs, $params) => $body.map(Into::into),
                _ => Err(crate::Error::InvalidArgument {
                    op: op.name(),
                    reason: "invalid kernel parameters",
                }),
            }
        })
    };
    (@bind $key:ident Factory(|$xs:pat_param, $params:pat_param, $stream:pat_param $(, $id:ident)?| $body:expr)) => {
        crate::backend::native::dispatch::KernelFn::Factory(|inputs, params, stream| {
            let op = crate::OpId::$key;
            $(let $id = op;)?
            match (inputs, params, stream) {
                ($xs, $params, $stream) => $body,
                _ => Err(crate::backend::native::registry::invalid_params(op)),
            }
        })
    };
    (@bind $key:ident Exclusive(|$x:ident, $other:pat_param, $params:pat_param, $id:ident| $body:expr)) => {
        crate::backend::native::dispatch::KernelFn::Exclusive(|$x, other, params| {
            let $id = crate::OpId::$key;
            match (other, params) {
                ($other, $params) => $body,
                _ => Err(crate::backend::native::registry::invalid_params($id)),
            }
        })
    };
    (@bind $key:ident Point(|[$(($x:ident, $l:ident)),+], $params:pat_param $(, $id:ident)?| $body:expr)) => {
        crate::backend::native::dispatch::KernelFn::Point(|inputs, params| {
            let op = crate::OpId::$key;
            $(let $id = op;)?
            let ([$((crate::Storage::Cpu($x), $l)),+], $params) = (inputs, params) else {
                return Err(crate::Error::UnsupportedBackendOperation { op: op.name() });
            };
            $body
        })
    };
    (@bind $key:ident Axis(|[$(($x:ident, $l:ident)),+], $axis:ident| $body:expr)) => {
        crate::backend::native::dispatch::KernelFn::Axis(|inputs, $axis| {
            let [$((crate::Storage::Cpu($x), $l)),+] = inputs else {
                return Err(crate::Error::UnsupportedBackendOperation { op: crate::OpId::$key.name() });
            };
            $body
        })
    };
    (@bind $key:ident Reduction($fun:path, $($arg:expr),+)) => {
        crate::backend::native::dispatch::KernelFn::Reduction(|x, layout, plan| $fun(x, layout, plan, $($arg),+))
    };
    (@bind $key:ident) => { crate::backend::native::dispatch::KernelFn::Typed };
    (@bind $key:ident $kind:ident($fun:path)) => {
        crate::backend::native::dispatch::KernelFn::$kind($fun)
    };
    ($name:ident; $($types:ident => [$($id:ident $(: $kind:ident($($args:tt)*))?),+ $(,)?]),+ $(,)?) => {
        pub(super) const $name: &[crate::backend::native::registry::Registration] = &[
            $($(crate::backend::native::registry::Registration::new(
                crate::OpId::$id, crate::backend::native::registry::$types,
                cpu_kernels!(@bind $id $($kind($($args)*))?)
            ),)+)+
        ];
    };
}

// These operations currently use typed tensor methods over native storage.
cpu_kernels! { TENSOR_METHODS;
    ALL => [
        PadSequence, MaskedSum, MaskedMean, Histogram, UniqueWithCounts, Tril, Triu,
        Cross, ToMask, Multinomial,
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
    pub(super) execute: KernelFn,
}

impl Registration {
    pub(super) const fn new(id: OpId, dtypes: &'static [DType], execute: KernelFn) -> Self {
        Self {
            definition: KernelDef {
                signature: execute.signature(),
                function_bound: !matches!(execute, KernelFn::Typed),
                ..KernelDef::new(id, dtypes)
            },
            execute,
        }
    }
}

const COUNT: usize = OpId::ALL.len();

// Both projections are populated together and checked against OP_DEFS at compile time.
struct Registry {
    definitions: [Option<KernelDef>; COUNT],
    bindings: [KernelFn; COUNT],
}

const fn register(table: &mut Registry, group: &[Registration]) {
    let mut i = 0;
    while i < group.len() {
        let entry = &group[i];
        let slot = entry.definition.id as usize;
        assert!(table.definitions[slot].is_none(), "duplicate CPU kernel");
        table.definitions[slot] = Some(entry.definition);
        table.bindings[slot] = entry.execute;
        i += 1;
    }
}

const REGISTRY: Registry = {
    let mut table = Registry {
        definitions: [None; COUNT],
        bindings: [KernelFn::Typed; COUNT],
    };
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
        assert!(
            id.definition()
                .accepts_signature(table.bindings[i].signature()),
            "invalid CPU kernel signature"
        );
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
            direct != matches!(table.bindings[i], KernelFn::Typed),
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
static BINDINGS: [KernelFn; COUNT] = REGISTRY.bindings;

pub(crate) fn execution_kernel(id: OpId) -> Option<CpuKernel> {
    let execute = BINDINGS[id as usize];
    if matches!(execute, KernelFn::Typed) {
        return None;
    }
    let definition = CPU_KERNELS[id as usize].as_ref()?;
    Some(CpuKernel {
        definition,
        execute,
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
    fn structured_binding_checks_params_and_requires_shape_only_when_used() -> crate::Result<()> {
        use crate::{Device, Error, OpOutput, OpParams, OutputSpec, Tensor};

        let x = Tensor::ones((2, 2), F32, &Device::Cpu)?;
        let empty = OutputSpec {
            output: OpOutput::Tensor,
            tensors: vec![],
            iterator_len: None,
        };
        let kernel = execution_kernel(OpId::Matmul).expect("matmul");
        assert!(matches!(
            kernel.dispatch_structured(&[&x, &x], &OpParams::Dim(0), &empty),
            Err(Error::InvalidArgument {
                op: "matmul",
                reason: "invalid kernel parameters"
            })
        ));
        assert!(matches!(
            kernel.dispatch_structured(&[&x, &x], &OpParams::None, &empty),
            Err(Error::InvalidArgument {
                op: "matmul",
                reason: "expected a concrete output"
            })
        ));
        execution_kernel(OpId::Norm)
            .expect("norm")
            .dispatch_structured(&[&x], &OpParams::None, &empty)?;
        Ok(())
    }

    #[test]
    fn factories_and_mutations_check_access_before_execution() -> crate::Result<()> {
        use crate::{Device, Error, ExclusiveOperand, ExclusiveTensor, OpParams, Tensor};

        let x = Tensor::ones(2, F32, &Device::Cpu)?;
        let like = execution_kernel(OpId::OnesLike).expect("ones_like");
        assert!(matches!(
            like.dispatch_factory(&[], &OpParams::None, None),
            Err(Error::InvalidArgument {
                op: "ones_like",
                ..
            })
        ));
        let random = execution_kernel(OpId::RandLike).expect("rand_like");
        assert!(matches!(
            random.dispatch_factory(&[&x], &OpParams::None, None),
            Err(Error::InvalidArgument {
                op: "rand_like",
                ..
            })
        ));
        let mut target = ExclusiveTensor::copy_from_tensor(&x)?;
        let swap = execution_kernel(OpId::Swap).expect("swap");
        assert!(matches!(
            swap.dispatch_exclusive(&mut target, ExclusiveOperand::Read(&x), &OpParams::None),
            Err(Error::InvalidArgument { op: "swap", .. })
        ));
        Ok(())
    }

    #[test]
    fn join_and_index_reject_missing_operands() {
        use crate::{Error, OpOutput, OpParams, OutputSpec, Shape};
        let cat = execution_kernel(OpId::Cat).expect("cat");
        assert!(matches!(
            cat.dispatch_join(&[], Shape::from(0), 0),
            Err(Error::EmptyTensorList)
        ));
        let scatter = execution_kernel(OpId::Scatter).expect("scatter");
        let empty = OutputSpec {
            output: OpOutput::Tensor,
            tensors: vec![],
            iterator_len: None,
        };
        assert!(matches!(
            scatter.dispatch_structured(&[], &OpParams::Dim(0), &empty),
            Err(Error::InvalidArgument {
                op: "scatter",
                reason: "invalid kernel parameters"
            })
        ));
    }

    #[test]
    fn storage_bindings_validate_operands_and_parameters() -> crate::Result<()> {
        use crate::backend::KernelArgs;
        use crate::{Device, Error, OpParams, Tensor};

        let x = Tensor::ones((2, 2), F32, &Device::Cpu)?;
        let operand = (x.storage(), x.layout());
        let softmax = execution_kernel(OpId::Softmax).expect("softmax");
        let masked = execution_kernel(OpId::MaskedSoftmax).expect("masked_softmax");
        assert!(matches!(
            softmax.dispatch(&[operand, operand], KernelArgs::Axis(0)),
            Err(Error::UnsupportedBackendOperation { op: "softmax" })
        ));
        assert!(matches!(
            masked.dispatch(&[operand], KernelArgs::Axis(0)),
            Err(Error::UnsupportedBackendOperation {
                op: "masked_softmax"
            })
        ));
        let add = execution_kernel(OpId::Add).expect("add");
        assert!(matches!(
            add.dispatch(&[operand, operand], KernelArgs::Point(&OpParams::Dim(0))),
            Err(Error::UnsupportedBackendOperation { op: "add" })
        ));
        Ok(())
    }

    #[test]
    fn axis_binding_rejects_point_arguments() {
        let kernel = execution_kernel(OpId::Cumsum).expect("cumsum");
        assert_eq!(kernel.definition.signature, crate::KernelSignature::Axis);
        assert!(kernel.definition.function_bound);
        assert!(matches!(
            kernel.dispatch(
                &[],
                crate::backend::KernelArgs::Point(&crate::OpParams::None)
            ),
            Err(crate::Error::UnsupportedBackendOperation { op: "cumsum" })
        ));
    }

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
