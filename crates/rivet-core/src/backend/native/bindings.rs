//! Generate static CPU implementations alongside their capability metadata.
// Use Op: Signature(function) to bind a typed implementation in its family.
macro_rules! cpu_kernels {
    (@bind $group:ident $op:ident $(<$ty:ident: $bound:path>)? ($($arg:pat_param),+) $body:block) => {
        impl $(<$ty: $bound>)? crate::tensor::ops::typed::Kernel<crate::tensor::ops::$group::$op $(<$ty>)?>
            for crate::CpuDevice
        {
            #[inline]
            fn run(
                ($($arg,)+): <crate::tensor::ops::$group::$op $(<$ty>)? as crate::tensor::ops::typed::KernelSpec>::Args<'_>,
            ) -> <crate::tensor::ops::$group::$op $(<$ty>)? as crate::tensor::ops::typed::KernelSpec>::Return
            $body
        }
    };
    (@impl $types:ident $op:ident |$xs:pat_param, $plan:pat_param| $body:expr) => {
        cpu_kernels!(@impl $types $op |$xs, _, $plan| $body);
    };
    (@impl $types:ident $op:ident |$xs:pat_param, $params:pat_param, $plan:pat_param| $body:expr) => {
        impl crate::tensor::ops::typed::SupportedDTypes<crate::tensor::ops::typed::$op>
            for crate::backend::native::CpuDevice
        {
            const DTYPES: &'static [crate::DType] = crate::backend::native::registry::$types;
        }
        cpu_kernels!(@bind typed $op ($xs, $params, $plan) { $body });
    };
    (@typed $types:ident $op:ident Parameter(|($x:ident, $l:ident), $param:pat_param $(, $id:ident)?| $body:expr)) => {
        cpu_kernels!(@impl $types $op |[input], $param, (shape, dtype)| {
            if <crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::REUSE_EMPTY && input.elem_count() == 0 {
                return Ok(input.clone());
            }
            let crate::backend::native::CpuInput { storage: $x, layout: $l } =
                crate::backend::native::adapter::native_input(input);
            $(let $id = crate::OpId::$op;)?
            crate::backend::native::adapter::finish(($body)?, shape, dtype)
        });
    };
    (@typed $types:ident $op:ident Axis(|[$(($x:ident, $l:ident)),+], $axis:ident| $body:expr)) => {
        cpu_kernels!(@impl $types $op |inputs, $axis| {
            let first = inputs[0];
            let [$(crate::backend::native::CpuInput {storage: $x, layout: $l}),+] =
                inputs.map(crate::backend::native::adapter::native_input);
            $(
                let expanded;
                let $l = if $l.shape() == first.shape() { $l } else {
                    expanded = $l.broadcast_as(first.shape())?;
                    expanded.as_ref()
                };
            )+
            let result: crate::backend::native::adapter::StorageResult = $body;
            let (values, other) = result?;
            if other.is_some() {
                return Err(crate::Error::UnsupportedBackendOperation { op: crate::OpId::$op.name() });
            }
            crate::backend::native::adapter::finish(values, first.shape().clone(), first.dtype())
        });
    };
    (@typed $types:ident $op:ident Point(|[$(($x:ident, $l:ident)),+] $(, $id:ident)?| $body:expr)) => {
        cpu_kernels!(@impl $types $op |inputs, (shape, dtype)| {
            let [$(crate::backend::native::CpuInput {storage: $x, layout: $l}),+] =
                inputs.map(crate::backend::native::adapter::native_input);
            $(
                let expanded;
                let $l = if <crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::BROADCAST
                    && $l.shape() != &shape {
                    expanded = $l.broadcast_as(&shape)?;
                    expanded.as_ref()
                } else { $l };
            )+
            $(let $id = crate::OpId::$op;)?
            crate::backend::native::adapter::finish($body?, shape, dtype)
        });
    };
    (@typed $types:ident $op:ident Reduction($fun:path $(, $arg:expr)*)) => {
        cpu_kernels!(@impl $types $op |[x], plan| {
            let a = crate::backend::native::adapter::native_input(x);
            let (values, other) = $fun(a.storage, a.layout, &plan $(, $arg)*)?;
            if other.is_some() {
                return Err(crate::Error::UnsupportedBackendOperation { op: crate::OpId::$op.name() });
            }
            let dtype = crate::tensor::ops::infer::reduction_dtype(crate::OpId::$op, x.dtype());
            crate::backend::native::adapter::finish(values, plan.shape, dtype)
        });
    };
    (@typed $types:ident $op:ident TypedPairReduction($fun:path $(, $arg:expr)*)) => {
        cpu_kernels!(@impl $types $op |[x], plan| {
            let a = crate::backend::native::adapter::native_input(x);
            let values = $fun(a.storage, a.layout, &plan $(, $arg)*)?;
            crate::backend::native::adapter::finish_pair(crate::OpId::$op, values, plan.shape, x.dtype(), x.dtype())
        });
    };
    (@typed $types:ident $op:ident TypedPairAxis(|[($x:ident, $l:ident)], $axis:ident| $body:expr)) => {
        cpu_kernels!(@impl $types $op |[input], $axis| {
            let crate::backend::native::CpuInput { storage: $x, layout: $l } =
                crate::backend::native::adapter::native_input(input);
            crate::backend::native::adapter::finish_pair(crate::OpId::$op, $body?, input.shape().clone(), input.dtype(), crate::DType::I64)
        });
    };
    (@typed $types:ident $op:ident TypedStructured(|$xs:pat_param, $plan:tt $(, $id:ident)?| $body:expr)) => {
        cpu_kernels!(@impl $types $op |$xs, $plan| {
            $(let $id = crate::OpId::$op;)?
            $body
        });
    };
    (@typed $types:ident $op:ident Factory(|$xs:pat_param, $params:pat_param, None $(, $id:ident)?| $body:expr)) => {
        cpu_kernels!(@bind special $op ($xs, params) {
            $(let $id = crate::OpId::$op;)?
            match params {
                $params => $body,
                _ => Err(crate::backend::native::adapter::invalid_params(crate::OpId::$op)),
            }
        });
    };
    (@typed $types:ident $op:ident Factory(|$xs:pat_param, $params:pat_param, Some($rng:ident)| $body:expr)) => {
        cpu_kernels!(@bind special $op ($xs, params, $rng) {
            match params {
                $params => $body,
                _ => Err(crate::backend::native::adapter::invalid_params(crate::OpId::$op)),
            }
        });
    };
    (@typed $types:ident $op:ident Exclusive(|$dst:ident, $other:pat_param, $params:pat_param, $id:ident| $body:expr)) => {
        cpu_kernels!(@bind special $op ($dst, $other, params) {
            let $id = crate::OpId::$op;
            let $params = params else {
                return Err(crate::backend::native::adapter::invalid_params($id));
            };
            $body
        });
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
        cpu_kernels!(@bind special $op ($xs, $params, $expected) {
            $body
        });
    };
    (@typed $types:ident $op:ident Join($fun:path)) => {
        cpu_kernels!(@bind special $op (xs, shape, axis) {
            if !crate::backend::native::registry::$types.contains(&xs[0].dtype()) {
                return Err(crate::Error::UnsupportedDTypeForOp { op: crate::OpId::$op.name(), dtype: xs[0].dtype() });
            }
            $fun(xs, shape, axis)
        });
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
        pub(in crate::backend::native) const $name: &[crate::backend::native::registry::Registration] = &[
            $($(crate::backend::native::registry::Registration {
                id: crate::OpId::$id,
                dtypes: crate::backend::native::registry::$types,
                signature: cpu_kernels!(@signature $kind),
            },)+)+
        ];
    };
}
