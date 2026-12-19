//! Generate static host implementations alongside their capability metadata.
// Use Op: Signature(function) to bind a typed implementation in its family.
macro_rules! host_kernels {
    (@bind $group:ident $op:ident $(<$ty:ident: $bound:path>)? ($($arg:pat_param),+) $body:block) => {
        impl $(<$ty: $bound>)? crate::host_kernels::HostCall for crate::tensor::ops::$group::$op $(<$ty>)?
        {
            #[inline]
            fn host_call(
                ($($arg,)+): <crate::tensor::ops::$group::$op $(<$ty>)? as crate::tensor::ops::typed::KernelSpec>::Args<'_>,
            ) -> <crate::tensor::ops::$group::$op $(<$ty>)? as crate::tensor::ops::typed::KernelSpec>::Return
            $body
        }
    };
    (@impl $types:ident $op:ident |$xs:pat_param, $plan:pat_param| $body:expr) => {
        host_kernels!(@impl $types $op |$xs, _, $plan| $body);
    };
    (@impl $types:ident $op:ident |$xs:pat_param, $params:pat_param, $plan:pat_param| $body:expr) => {
        host_kernels!(@bind typed $op ($xs, $params, $plan) { $body });
    };
    (@typed $types:ident $op:ident Parameter(|($x:ident, $l:ident), $param:pat_param $(, $id:ident)?| $body:expr)) => {
        host_kernels!(@impl $types $op |[input], $param, (shape, dtype)| {
            if <crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::REUSE_EMPTY && input.elem_count() == 0 {
                return Ok(input.clone());
            }
            let crate::host_kernels::HostInput { storage: $x, layout: $l } =
                crate::host_kernels::adapter::host_input(input)?;
            $(let $id = crate::OpId::$op;)?
            crate::host_kernels::adapter::finish(($body)?, shape, dtype)
        });
    };
    (@typed $types:ident $op:ident Axis(|[$(($x:ident, $l:ident)),+], $axis:ident| $body:expr)) => {
        host_kernels!(@impl $types $op |inputs, $axis| {
            let first = inputs[0];
            let [$($x),+] = inputs;
            $(
                let crate::host_kernels::HostInput {storage: $x, layout: $l} =
                    crate::host_kernels::adapter::host_input($x)?;
                let expanded;
                let $l = if $l.shape() == first.shape() { $l } else {
                    expanded = $l.broadcast_as(first.shape())?;
                    expanded.as_ref()
                };
            )+
            let result: crate::host_kernels::adapter::StorageResult = $body;
            let (values, other) = result?;
            if other.is_some() {
                return Err(crate::Error::UnsupportedBackendOperation { op: crate::OpId::$op.name() });
            }
            crate::host_kernels::adapter::finish(values, first.shape().clone(), first.dtype())
        });
    };
    (@typed $types:ident $op:ident Point(|[$(($x:ident, $l:ident)),+] $(, $id:ident)?| $body:expr)) => {
        host_kernels!(@impl $types $op |inputs, (shape, dtype)| {
            let [$($x),+] = inputs;
            $(
                let crate::host_kernels::HostInput {storage: $x, layout: $l} =
                    crate::host_kernels::adapter::host_input($x)?;
                let expanded;
                let $l = if <crate::tensor::ops::typed::$op as crate::tensor::ops::typed::TensorOp>::BROADCAST
                    && $l.shape() != &shape {
                    expanded = $l.broadcast_as(&shape)?;
                    expanded.as_ref()
                } else { $l };
            )+
            $(let $id = crate::OpId::$op;)?
            crate::host_kernels::adapter::finish($body?, shape, dtype)
        });
    };
    (@typed $types:ident $op:ident Reduction($fun:path $(, $arg:expr)*)) => {
        host_kernels!(@impl $types $op |[x], plan| {
            let a = crate::host_kernels::adapter::host_input(x)?;
            let (values, other) = $fun(a.storage, a.layout, &plan $(, $arg)*)?;
            if other.is_some() {
                return Err(crate::Error::UnsupportedBackendOperation { op: crate::OpId::$op.name() });
            }
            let dtype = crate::tensor::ops::infer::reduction_dtype(crate::OpId::$op, x.dtype());
            crate::host_kernels::adapter::finish(values, plan.shape, dtype)
        });
    };
    (@typed $types:ident $op:ident TypedPairReduction($fun:path $(, $arg:expr)*)) => {
        host_kernels!(@impl $types $op |[x], plan| {
            let a = crate::host_kernels::adapter::host_input(x)?;
            let values = $fun(a.storage, a.layout, &plan $(, $arg)*)?;
            crate::host_kernels::adapter::finish_pair(crate::OpId::$op, values, plan.shape, x.dtype(), x.dtype())
        });
    };
    (@typed $types:ident $op:ident TypedPairAxis(|[($x:ident, $l:ident)], $axis:ident| $body:expr)) => {
        host_kernels!(@impl $types $op |[input], $axis| {
            let crate::host_kernels::HostInput { storage: $x, layout: $l } =
                crate::host_kernels::adapter::host_input(input)?;
            crate::host_kernels::adapter::finish_pair(crate::OpId::$op, $body?, input.shape().clone(), input.dtype(), crate::DType::I64)
        });
    };
    (@typed $types:ident $op:ident TypedStructured(|$xs:pat_param, $plan:tt $(, $id:ident)?| $body:expr)) => {
        host_kernels!(@impl $types $op |$xs, $plan| {
            $(let $id = crate::OpId::$op;)?
            $body
        });
    };
    (@typed $types:ident $op:ident Factory(Forward)) => {
        host_kernels!(@bind special $op (xs, params) {
            crate::tensor::ops::forward::Forward::forward(crate::primitives::$op, &xs, params)
        });
    };
    (@typed $types:ident $op:ident Factory(|$xs:pat_param, $params:pat_param, Some($rng:ident)| $body:expr)) => {
        host_kernels!(@bind special $op ($xs, params, $rng) {
            match params {
                $params => $body,
                _ => Err(crate::host_kernels::adapter::invalid_params(crate::OpId::$op)),
            }
        });
    };
    (@typed $types:ident $op:ident Exclusive(|$dst:ident, $other:pat_param, $params:pat_param, $id:ident| $body:expr)) => {
        host_kernels!(@bind special $op ($dst, $other, params) {
            let $id = crate::OpId::$op;
            let $params = params else {
                return Err(crate::host_kernels::adapter::invalid_params($id));
            };
            $body
        });
    };
    (@typed $types:ident $op:ident Structured(Dense $pattern:pat)) => {
        host_kernels!(@output $op |xs, params, expected| {
            let op = crate::OpId::$op;
            if !op.primitive().schema.inputs.accepts(xs.len()) || !matches!(params, $pattern) {
                return Err(crate::Error::InvalidArgument {
                    op: op.name(), reason: "invalid kernel parameters",
                });
            }
            let spec = expected.tensors.first().and_then(|t| t.concrete())
                .ok_or(crate::Error::InvalidArgument {
                    op: op.name(), reason: "expected a concrete output",
                })?;
            crate::host_kernels::adapter::dense(op, xs, params, spec)
        });
    };
    (@typed $types:ident $op:ident Structured(Forward)) => {
        host_kernels!(@typed $types $op Output(Forward));
    };
    (@typed $types:ident $op:ident Structured(|$xs:pat_param, $params:pat, $shape:ident $(, $id:ident)?| $body:expr)) => {
        host_kernels!(@output $op |inputs, params, expected| {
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
    (@typed $types:ident $op:ident Output(Forward)) => {
        host_kernels!(@output $op |inputs, params, _expected| {
            crate::tensor::ops::forward::Forward::forward(crate::primitives::$op, inputs, params)
        });
    };
    (@typed $types:ident $op:ident Output(|$xs:pat_param, $params:pat_param| $body:expr)) => {
        host_kernels!(@output $op |inputs, params, _expected| {
            match (inputs, params) {
                ($xs, $params) => $body,
                _ => Err(crate::Error::InvalidArgument {
                    op: crate::OpId::$op.name(), reason: "invalid kernel parameters",
                }),
            }
        });
    };
    (@output $op:ident |$xs:ident, $params:ident, $expected:ident| $body:expr) => {
        host_kernels!(@bind special $op ($xs, $params, $expected) {
            $body
        });
    };
    (@typed $types:ident $op:ident Join($fun:path)) => {
        host_kernels!(@bind special $op (xs, shape, axis) {
            if !crate::host_kernels::registry::$types.contains(&xs[0].dtype()) {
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
        $($(host_kernels!(@typed $types $id $kind $(($($args)*))?);)+)+
        pub(in crate::host_kernels) const $name: &[crate::host_kernels::registry::Registration] = &[
            $($(crate::host_kernels::registry::Registration {
                id: crate::OpId::$id,
                dtypes: crate::host_kernels::registry::$types,
                signature: host_kernels!(@signature $kind),
            },)+)+
        ];
    };
}
