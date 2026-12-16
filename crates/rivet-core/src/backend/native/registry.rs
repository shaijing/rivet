//! CPU capabilities in OpId order. The frontend owns operation identity.
use super::{kernels, storage};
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

pub(super) fn finish(
    values: super::CpuStorage,
    shape: crate::Shape,
    dtype: DType,
) -> crate::Result<crate::Tensor> {
    if values.dtype() != dtype {
        return Err(crate::Error::UnexpectedDType {
            expected: dtype,
            actual: values.dtype(),
        });
    }
    super::dispatch::native_output((values, shape))
}

pub(super) fn finish_pair(
    op: OpId,
    (values, aux): (super::CpuStorage, Option<super::CpuStorage>),
    shape: crate::Shape,
    dtype: DType,
    aux_dtype: DType,
) -> crate::Result<(crate::Tensor, crate::Tensor)> {
    let aux = aux.ok_or_else(|| crate::Error::UnsupportedBackendOperation { op: op.name() })?;
    Ok((
        finish(values, shape.clone(), dtype)?,
        finish(aux, shape, aux_dtype)?,
    ))
}

// Use Op: Signature(function) to bind a typed implementation in its family.
macro_rules! cpu_kernels {
    (@impl $types:ident $op:ident |$xs:pat_param, $plan:pat_param| $body:expr) => {
        cpu_kernels!(@impl $types $op |$xs, _, $plan| $body);
    };
    (@impl $types:ident $op:ident |$xs:pat_param, $params:pat_param, $plan:pat_param| $body:expr) => {
        impl crate::tensor::ops::typed::Kernel<crate::tensor::ops::typed::$op>
            for crate::backend::native::CpuDevice
        {
            const DTYPES: &'static [crate::DType] = crate::backend::native::registry::$types;

            fn run(
                $xs: <crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::Inputs<'_>,
                $params: <crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::Params<'_>,
                $plan: <crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::Plan,
            ) -> crate::Result<<crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::Output> {
                $body
            }
        }
    };
    (@typed $types:ident $op:ident Parameter(|($x:ident, $l:ident), $param:pat_param $(, $id:ident)?| $body:expr)) => {
        cpu_kernels!(@impl $types $op |[input], $param, (shape, dtype)| {
            if <crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::REUSE_EMPTY && input.elem_count() == 0 {
                return Ok(input.clone());
            }
            let crate::backend::native::CpuInput { storage: $x, layout: $l } =
                crate::backend::native::dispatch::native_input(input);
            $(let $id = crate::OpId::$op;)?
            crate::backend::native::registry::finish(($body)?, shape, dtype)
        });
    };
    (@typed $types:ident $op:ident Axis(|[$(($x:ident, $l:ident)),+], $axis:ident| $body:expr)) => {
        cpu_kernels!(@impl $types $op |inputs, $axis| {
            let first = inputs[0];
            let [$(crate::backend::native::CpuInput {storage: $x, layout: $l}),+] =
                inputs.map(crate::backend::native::dispatch::native_input);
            $(
                let expanded;
                let $l = if $l.shape() == first.shape() { $l } else {
                    expanded = $l.broadcast_as(first.shape())?;
                    &expanded
                };
            )+
            let result: crate::backend::native::dispatch::StorageResult = $body;
            let (values, other) = result?;
            if other.is_some() {
                return Err(crate::Error::UnsupportedBackendOperation { op: crate::OpId::$op.name() });
            }
            crate::backend::native::registry::finish(values, first.shape().clone(), first.dtype())
        });
    };
    (@typed $types:ident $op:ident Point(|[$(($x:ident, $l:ident)),+] $(, $id:ident)?| $body:expr)) => {
        cpu_kernels!(@impl $types $op |inputs, (shape, dtype)| {
            let [$(crate::backend::native::CpuInput {storage: $x, layout: $l}),+] =
                inputs.map(crate::backend::native::dispatch::native_input);
            $(
                let expanded;
                let $l = if <crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::BROADCAST
                    && $l.shape() != &shape {
                    expanded = $l.broadcast_as(&shape)?;
                    &expanded
                } else { $l };
            )+
            $(let $id = crate::OpId::$op;)?
            crate::backend::native::registry::finish($body?, shape, dtype)
        });
    };
    (@typed $types:ident $op:ident Reduction($fun:path $(, $arg:expr)*)) => {
        cpu_kernels!(@impl $types $op |[x], plan| {
            let a = crate::backend::native::dispatch::native_input(x);
            let (values, other) = $fun(a.storage, a.layout, &plan $(, $arg)*)?;
            if other.is_some() {
                return Err(crate::Error::UnsupportedBackendOperation { op: crate::OpId::$op.name() });
            }
            let dtype = crate::tensor::ops::infer::reduction_dtype(crate::OpId::$op, x.dtype());
            crate::backend::native::registry::finish(values, plan.shape, dtype)
        });
    };
    (@typed $types:ident $op:ident TypedPairReduction($fun:path $(, $arg:expr)*)) => {
        cpu_kernels!(@impl $types $op |[x], plan| {
            let a = crate::backend::native::dispatch::native_input(x);
            let values = $fun(a.storage, a.layout, &plan $(, $arg)*)?;
            crate::backend::native::registry::finish_pair(crate::OpId::$op, values, plan.shape, x.dtype(), x.dtype())
        });
    };
    (@typed $types:ident $op:ident TypedPairAxis(|[($x:ident, $l:ident)], $axis:ident| $body:expr)) => {
        cpu_kernels!(@impl $types $op |[input], $axis| {
            let crate::backend::native::CpuInput { storage: $x, layout: $l } =
                crate::backend::native::dispatch::native_input(input);
            crate::backend::native::registry::finish_pair(crate::OpId::$op, $body?, input.shape().clone(), input.dtype(), crate::DType::I64)
        });
    };
    (@typed $types:ident $op:ident TypedStructured(|$xs:pat_param, $plan:tt $(, $id:ident)?| $body:expr)) => {
        cpu_kernels!(@impl $types $op |$xs, $plan| {
            $(let $id = crate::OpId::$op;)?
            $body
        });
    };
    (@typed $types:ident $op:ident Factory(|$xs:pat_param, $params:pat_param, None $(, $id:ident)?| $body:expr)) => {
        impl crate::tensor::ops::special::FactoryKernel<crate::tensor::ops::special::$op>
            for crate::backend::native::CpuDevice {
            fn create(
                $xs: <crate::tensor::ops::special::$op as crate::tensor::ops::special::FactoryOp>::Inputs<'_>,
                params: &crate::OpParams,
            ) -> crate::Result<crate::Tensor> {
                $(let $id = crate::OpId::$op;)?
                match params {
                    $params => $body,
                    _ => Err(crate::backend::native::registry::invalid_params(crate::OpId::$op)),
                }
            }
        }
    };
    (@typed $types:ident $op:ident Factory(|$xs:pat_param, $params:pat_param, Some($rng:ident)| $body:expr)) => {
        impl crate::tensor::ops::special::RandomKernel<crate::tensor::ops::special::$op>
            for crate::backend::native::CpuDevice {
            fn draw(
                $xs: <crate::tensor::ops::special::$op as crate::tensor::ops::special::FactoryOp>::Inputs<'_>,
                params: &crate::OpParams,
                $rng: &mut crate::Generator,
            ) -> crate::Result<crate::Tensor> {
                match params {
                    $params => $body,
                    _ => Err(crate::backend::native::registry::invalid_params(crate::OpId::$op)),
                }
            }
        }
    };
    (@typed $types:ident $op:ident Exclusive(|$dst:ident, $other:pat_param, $params:pat_param, $id:ident| $body:expr)) => {
        impl crate::tensor::ops::special::ExclusiveKernel<crate::tensor::ops::special::$op>
            for crate::backend::native::CpuDevice {
            fn update(
                $dst: &mut crate::ExclusiveTensor,
                $other: <crate::tensor::ops::special::$op as crate::tensor::ops::special::Mutation>::Other<'_>,
                params: &crate::OpParams,
            ) -> crate::Result<()> {
                let $id = crate::OpId::$op;
                let $params = params else {
                    return Err(crate::backend::native::registry::invalid_params($id));
                };
                $body
            }
        }
    };
    (@typed $types:ident $op:ident Structured($adapter:ident, $method:ident)) => {
        cpu_kernels!(@typed $types $op Output($adapter, $method));
    };
    (@typed $types:ident $op:ident Structured(|$xs:pat_param, $params:pat, $shape:ident $(, $id:ident)?| $body:expr)) => {
        cpu_kernels!(@output $op |inputs, params, expected| {
            let op = crate::OpId::$op;
            $(let $id = op;)?
            let $shape = || expected.tensors.first()
                .and_then(|t| t.concrete())
                .map(|t| t.shape)
                .ok_or(crate::Error::InvalidArgument {
                    op: op.name(), reason: "expected a concrete output",
                });
            match (inputs, params) {
                ($xs, $params) => $body,
                _ => Err(crate::Error::InvalidArgument {
                    op: op.name(), reason: "invalid kernel parameters",
                }),
            }
        });
    };
    (@typed $types:ident $op:ident Output($adapter:ident, $method:ident)) => {
        cpu_kernels!(@output $op |inputs, params, _expected| {
            crate::tensor::ops::execute::$adapter(crate::OpId::$op, inputs, params, crate::Tensor::$method)
        });
    };
    (@typed $types:ident $op:ident Output(|$xs:pat_param, $params:pat_param| $body:expr)) => {
        cpu_kernels!(@output $op |inputs, params, _expected| {
            match (inputs, params) {
                ($xs, $params) => $body,
                _ => Err(crate::Error::InvalidArgument {
                    op: crate::OpId::$op.name(), reason: "invalid kernel parameters",
                }),
            }
        });
    };
    (@output $op:ident |$xs:ident, $params:ident, $expected:ident| $body:expr) => {
        impl crate::tensor::ops::special::OutputKernel<crate::tensor::ops::special::$op>
            for crate::backend::native::CpuDevice {
            fn run($xs: &[&crate::Tensor], $params: &crate::OpParams, $expected: &crate::OutputSpec)
                -> crate::Result<<crate::tensor::ops::special::$op as crate::tensor::ops::special::OutputOp>::Output> {
                $body
            }
        }
    };
    (@typed $types:ident $op:ident Join($fun:path)) => {
        impl crate::tensor::ops::special::JoinKernel<crate::tensor::ops::special::$op>
            for crate::backend::native::CpuDevice {
            fn join(xs: &[&crate::Tensor], shape: crate::Shape, axis: usize) -> crate::Result<crate::Tensor> {
                if !crate::backend::native::registry::$types.contains(&xs[0].dtype()) {
                    return Err(crate::Error::UnsupportedDTypeForOp { op: crate::OpId::$op.name(), dtype: xs[0].dtype() });
                }
                $fun(xs, shape, axis)
            }
        }
    };
    (@typed $types:ident $op:ident Composite) => {};
    (@signature Composite) => { None };
    (@signature Parameter) => { Some(crate::KernelSignature::Point) };
    (@signature TypedPairAxis) => { Some(crate::KernelSignature::Axis) };
    (@signature TypedPairReduction) => { Some(crate::KernelSignature::Reduction) };
    (@signature TypedStructured) => { Some(crate::KernelSignature::Structured) };
    (@signature Output) => { Some(crate::KernelSignature::Structured) };
    (@signature $kind:ident) => { Some(crate::KernelSignature::$kind) };
    ($name:ident; $($types:ident => [$($id:ident: $kind:ident $(($($args:tt)*))?),+ $(,)?]),+ $(,)?) => {
        $($(cpu_kernels!(@typed $types $id $kind $(($($args)*))?);)+)+
        pub(super) const $name: &[crate::backend::native::registry::Registration] = &[
            $($(crate::backend::native::registry::Registration {
                id: crate::OpId::$id,
                dtypes: crate::backend::native::registry::$types,
                signature: cpu_kernels!(@signature $kind),
            },)+)+
        ];
    };
}

pub(super) struct Registration {
    pub(super) id: OpId,
    pub(super) dtypes: &'static [DType],
    pub(super) signature: Option<crate::KernelSignature>,
}

const COUNT: usize = OpId::ALL.len();

struct Registry {
    definitions: [Option<KernelDef>; COUNT],
    dtypes: [&'static [DType]; COUNT],
}

const fn register(table: &mut Registry, group: &[Registration]) {
    let mut i = 0;
    while i < group.len() {
        let entry = &group[i];
        let slot = entry.id as usize;
        assert!(table.dtypes[slot].is_empty(), "duplicate CPU registration");
        assert!(!entry.dtypes.is_empty(), "empty CPU dtype contract");
        table.dtypes[slot] = entry.dtypes;
        if let Some(signature) = entry.signature {
            table.definitions[slot] = Some(KernelDef::new(entry.id, entry.dtypes, signature));
        }
        i += 1;
    }
}

const REGISTRY: Registry = {
    let mut table = Registry {
        definitions: [None; COUNT],
        dtypes: [&[]; COUNT],
    };
    register(&mut table, storage::KERNELS);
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
        assert!(
            matches!(kind, OpKind::InPlace) == id.definition().can_apply_exclusive(),
            "invalid exclusive signature"
        );
        assert!(
            direct == table.definitions[i].is_some(),
            "missing or misplaced CPU binding"
        );
        if let Some(binding) = table.definitions[i] {
            assert!(
                id.definition().accepts_signature(binding.signature),
                "invalid CPU kernel signature"
            );
        }
        assert!(
            table.definitions[i].is_some() != matches!(kind, OpKind::View | OpKind::Composite),
            "missing or misplaced CPU kernel"
        );
        if matches!(kind, OpKind::View) {
            assert!(
                table.dtypes[i].is_empty(),
                "views cannot register CPU kernels"
            );
            table.dtypes[i] = ALL;
        }
        assert!(!table.dtypes[i].is_empty(), "missing CPU dtype contract");
        i += 1;
    }
    table
};

/// Direct CPU capabilities in OpId order. Views and composites have no entry.
pub static CPU_KERNELS: [Option<KernelDef>; COUNT] = REGISTRY.definitions;
static DTYPES: [&[DType]; COUNT] = REGISTRY.dtypes;

pub(super) fn supported_dtypes(op: OpId) -> &'static [DType] {
    DTYPES[op as usize]
}

#[cfg(test)]
mod tests {
    use super::super::CpuDevice;
    use super::*;
    use crate::tensor::ops::special;

    #[test]
    fn structured_binding_checks_params_and_requires_shape_only_when_used() -> crate::Result<()> {
        use crate::{Device, Error, OpOutput, OpParams, OutputSpec, Tensor};
        let x = Tensor::ones((2, 2), F32, &Device::Cpu)?;
        let indices = Tensor::zeros(2, I64, &Device::Cpu)?;
        let empty = OutputSpec {
            output: OpOutput::Tensor,
            tensors: vec![],
            iterator_len: None,
        };
        let select = <CpuDevice as special::OutputKernel<special::IndexSelect>>::run;
        assert!(matches!(
            select(&[&x, &indices], &OpParams::None, &empty),
            Err(Error::InvalidArgument {
                op: "index_select",
                reason: "invalid kernel parameters"
            })
        ));
        assert!(matches!(
            select(&[&x, &indices], &OpParams::Dim(0), &empty),
            Err(Error::InvalidArgument {
                op: "index_select",
                reason: "expected a concrete output"
            })
        ));
        <CpuDevice as special::OutputKernel<special::IsNan>>::run(&[&x], &OpParams::None, &empty)?;
        Ok(())
    }

    #[test]
    fn factories_and_mutations_check_access_before_execution() -> crate::Result<()> {
        use crate::{Device, Error, ExclusiveOperand, ExclusiveTensor, OpParams, Tensor};

        let x = Tensor::ones(2, F32, &Device::Cpu)?;
        assert!(matches!(
            special::factory::<special::OnesLike>(&Device::Cpu, &[], &OpParams::None),
            Err(Error::InvalidArgument {
                op: "ones_like",
                ..
            })
        ));
        let mut rng = crate::Generator::new(13);
        assert!(matches!(
            special::random::<special::RandLike>(&Device::Cpu, &[&x], &OpParams::Dim(1), &mut rng),
            Err(Error::InvalidArgument {
                op: "rand_like",
                ..
            })
        ));
        let mut target = ExclusiveTensor::copy_from_tensor(&x)?;
        assert!(matches!(
            target.apply(OpId::Swap, ExclusiveOperand::Read(&[&x]), &OpParams::None),
            Err(Error::InvalidArgument { op: "swap", .. })
        ));
        Ok(())
    }

    #[test]
    fn join_and_index_reject_missing_operands() {
        use crate::{Error, OpOutput, OpParams, OutputSpec, Tensor};
        assert!(matches!(Tensor::cat(&[], 0), Err(Error::EmptyTensorList)));
        let scatter = <CpuDevice as special::OutputKernel<special::Scatter>>::run;
        let empty = OutputSpec {
            output: OpOutput::Tensor,
            tensors: vec![],
            iterator_len: None,
        };
        assert!(matches!(
            scatter(&[], &OpParams::Dim(0), &empty),
            Err(Error::InvalidArgument {
                op: "scatter",
                reason: "invalid kernel parameters"
            })
        ));
    }

    #[test]
    fn storage_bindings_validate_operands_and_parameters() -> crate::Result<()> {
        use crate::{Device, Error, OpParams, Tensor};

        let x = Tensor::ones((2, 2), F32, &Device::Cpu)?;
        for (op, xs) in [
            (OpId::Softmax, vec![&x, &x]),
            (OpId::MaskedSoftmax, vec![&x]),
        ] {
            assert!(matches!(
                Tensor::apply(op, &xs, &OpParams::Dim(0)),
                Err(Error::InvalidArgument {
                    reason: "wrong number of tensor operands",
                    ..
                })
            ));
        }
        assert!(matches!(
            Tensor::apply(OpId::Add, &[&x, &x], &OpParams::Dim(0)),
            Err(Error::InvalidArgument { op: "add", .. })
        ));
        Ok(())
    }

    #[test]
    fn axis_binding_rejects_point_arguments() -> crate::Result<()> {
        use crate::{Device, Error, OpParams, Tensor};
        let def = CPU_KERNELS[OpId::Cumsum as usize].unwrap();
        assert_eq!(def.signature, crate::KernelSignature::Axis);
        assert!(def.function_bound);
        let x = Tensor::ones(2, F32, &Device::Cpu)?;
        assert!(matches!(
            Tensor::apply(OpId::Cumsum, &[&x], &OpParams::None),
            Err(Error::InvalidArgument { op: "cumsum", .. })
        ));
        Ok(())
    }

    #[test]
    fn static_contracts_publish_capabilities() {
        for group in std::iter::once(&storage::KERNELS).chain(kernels::FAMILIES.iter()) {
            for entry in *group {
                let id = entry.id;
                let def = CPU_KERNELS[id as usize];
                assert_eq!(def.map(|k| k.signature), entry.signature, "{id}");
                assert_eq!(supported_dtypes(id), entry.dtypes, "{id}");
            }
        }
    }

    #[test]
    fn frontend_signatures_match_published_definitions() {
        for &id in OpId::ALL {
            let kernel = CPU_KERNELS[id as usize];
            assert_eq!(
                kernel.is_some(),
                id.definition().uses_kernel_dispatch(),
                "{id}"
            );
            if let Some(def) = kernel {
                assert!(id.definition().accepts_signature(def.signature), "{id}");
                assert_eq!(def.id, id);
                for &dtype in ALL {
                    assert_eq!(
                        crate::Device::Cpu.supports(id, dtype),
                        def.supports(dtype),
                        "{id}"
                    );
                }
            }
        }
    }
}
