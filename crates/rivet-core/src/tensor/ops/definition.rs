use crate::tensor::ops::Primitive;

/// Device-specific capabilities paired with the canonical definition.
#[derive(Clone, Copy, Debug)]
pub struct OpInfo {
    pub definition: &'static Primitive,
    pub supported_dtypes: &'static [crate::DType],
}

// "as" selects the canonical registry key. Aliases only affect name lookup.
macro_rules! define_ops {
    (@param) => { $crate::ParamRule::Static };
    (@param Mixed) => { $crate::ParamRule::Mixed };
    (@param Dynamic) => { $crate::ParamRule::Dynamic };
    (@param $side:ident $target:ident) => { $crate::ParamRule::$side($crate::OpId::$target) };
    (@cpu_dtypes) => { None };
    (@cpu_dtypes cpu_all) => { Some($crate::ir::dtypes::all) };
    (@cpu_dtypes cpu_float) => { Some($crate::ir::dtypes::float) };
    (@cpu_dtypes cpu_mask) => { Some($crate::ir::dtypes::mask) };
    (@cpu_dtypes cpu_linalg) => { Some($crate::ir::dtypes::linalg) };

    (@host $kind:ident $group:ident) => { $crate::ir::dtypes::$group };
    (@host View) => { $crate::ir::dtypes::all };
    (@host Transfer) => { $crate::ir::dtypes::all };
    (@host $kind:ident) => { &[] };
    (@eager $kind:ident shared $group:ident) => { Some($crate::tensor::ops::primitive::EagerDTypes::Shared($crate::ir::dtypes::$group)) };
    (@eager $kind:ident cpu $group:ident) => { Some($crate::tensor::ops::primitive::EagerDTypes::Cpu($crate::ir::dtypes::$group)) };
    (@eager View) => { Some($crate::tensor::ops::primitive::EagerDTypes::Shared($crate::ir::dtypes::all)) };
    (@eager Transfer) => { Some($crate::tensor::ops::primitive::EagerDTypes::Shared($crate::ir::dtypes::all)) };
    (@eager InPlace) => { Some($crate::tensor::ops::primitive::EagerDTypes::Cpu($crate::ir::dtypes::linalg)) };
    (@eager $kind:ident) => { None };
    (@shared) => { &[] };
    (@shared $group:ident) => { $crate::ir::dtypes::$group };
    (@lowering $id:ident) => { None };
    (@lowering $id:ident $policy:ident [$($cpu:ident)?] [$($types:ident)?]) => {
        Some($crate::LoweringRegistration::of::<$crate::primitives::$id>(
            $crate::tensor::ops::define_ops!(@cpu_dtypes $($cpu)?),
            $crate::tensor::ops::define_ops!(@shared $($types)?)
        ))
    };
    (@ir_kind InPlace $args:tt) => { $crate::IrKind::Effectful };
    (@ir_kind $kind:ident [rng $(,$arg:ident)*]) => { $crate::IrKind::Effectful };
    (@ir_kind $kind:ident [$first:ident $(,$arg:ident)*]) => { $crate::tensor::ops::define_ops!(@ir_kind $kind [$($arg),*]) };
    (@ir_kind Factory []) => { $crate::IrKind::Capture };
    (@ir_kind $kind:ident []) => { $crate::IrKind::Unsupported };
    (@ir_kind $kind:ident $args:tt $codec:ident) => { $crate::IrKind::Direct };
    (@staging Iterator $kind:ident $args:tt) => { $crate::IrKind::Composite };
    (@staging $out:ident $kind:ident $args:tt $($codec:ident)?) => {
        $crate::tensor::ops::define_ops!(@ir_kind $kind $args $($codec)?)
    };
    (@jet $strategy:ident $override:ident) => { $crate::tensor::ad::$override };
    (@jet Custom) => { compile_error!("custom JVP requires a static jet strategy") };
    (@jet $strategy:ident) => { $crate::tensor::ad::$strategy };
    (@infer $rule:ident) => { $crate::tensor::ops::infer::$rule };
    (@infer $rule:ident $source:ident) => {
        |ctx| $crate::tensor::ops::infer::$rule(ctx, $crate::OpId::$source)
    };
    (@bind_lowering $id:ident $method:ident [] []) => {};
    (@bind_lowering $id:ident $method:ident [] [$emit:ident]) => {
        fn lower(call: $crate::ir::LoweringCall<'_, '_>) -> $crate::Result<()> {
            call.$emit()
        }
    };
    (@bind_lowering $id:ident $method:ident [] [factor($vendor:ident)]) => {
        const VENDOR_FFI: Option<$crate::VendorFfiRegistration> = {
            struct Binding;
            impl $crate::backend::xla::vendor_ffi::VendorOp for Binding {
                const OP: $crate::OpId = $crate::OpId::$id;
                const CPU: &'static str = concat!("rivet_cpu_", stringify!($vendor), "_v1");
                const CUDA: Option<&'static str> = Some(concat!("rivet_cuda_", stringify!($vendor), "_v1"));
            }
            Some($crate::VendorFfiRegistration::of::<Binding>())
        };
    };
    (@bind_lowering $id:ident $method:ident [$kernel:path] []) => {
        const VENDOR_FFI: Option<$crate::VendorFfiRegistration> = {
            struct Binding;
            impl $crate::backend::xla::vendor_ffi::VendorOp for Binding {
                const OP: $crate::OpId = $crate::OpId::$id;
                const CPU: &'static str = concat!("rivet_cpu_", stringify!($method), "_v1");
                const ADAPTER: Option<(&'static str, $crate::backend::xla::vendor_ffi::Adapter)> =
                    Some((stringify!($kernel), $kernel));
            }
            Some($crate::VendorFfiRegistration::of::<Binding>())
        };
    };
    (@key $method:ident) => { stringify!($method) };
    (@key $method:ident $key:literal) => { $key };
    ($family:ident; $($(#[$doc:meta])* $slot:literal: $id:ident => $owner:ident::$method:ident $(as $key:literal)? $(aliases [$($alias:literal),+])?,
        $kind:ident, $arity:ident($($count:tt),+) -> $output:ident [$($param:ident),*] => $rule:ident $(($source:ident))? $(, $forward:ident)? $(eager($target:ident $eager:ident))? $(host($host:ident))? jvp($strategy:ident) $(jet($jet:ident))? $(batch($batch:ident $(, $bt:tt)?))? $(param($side:ident $($binary:ident)?))? $(ir($codec:ident $wire:literal) lowering($lower:ident $(kernel($kernel:path))? $(, $cpu:ident)? $(shared($types:ident))? $(=> $emit:ident $(($vendor:ident))?)?))?;)+) => {
        mod ir_ops {
            #[allow(unused_imports)]
            use pliron::builtin::op_interfaces::{NOpdsInterface, NResultsInterface};
            $(
                $crate::ir::declare!($id $arity($($count),+) $output [$($codec $wire)?]);
            )+
        }
        $(
            $(
                impl $crate::LoweringRule for $crate::primitives::$id {
                    const RULE: $crate::LoweringPolicy = $crate::LoweringPolicy::$lower;
                    $crate::tensor::ops::define_ops!(@bind_lowering $id $method [$($kernel)?] [$($emit $(($vendor))?)?]);
                }
            )?
            $crate::tensor::batch::register!($id ($($count),+) [$($batch $($bt)?)?]);
            impl $crate::tensor::ad::JetRegistration for $crate::primitives::$id {
                type Jet = $crate::tensor::ops::define_ops!(@jet $strategy $($jet)?);
            }
            impl $crate::tensor::ad::JvpRegistration for $crate::primitives::$id {
                type Rule = $crate::tensor::ad::$strategy;
            }
            $crate::tensor::ops::definition::forward! {
                [$($forward)?] $kind $(#[$doc])* $id $method $arity($($count),+) $output [$($param),*]
            }
        )+
        #[allow(non_upper_case_globals)]
        #[deny(dead_code)]
        pub(crate) mod defs {
            use $crate::tensor::ops::{OpArity, Primitive, OpFamily, OpId, OpKind, OpOutput, OpSchema, define_ops};
            // Pass the local declarations to the registry without a second list of IDs.
            macro_rules! collect {
                ($next:ident, $state:tt) => {
                    $next! { $state $( $slot: $id [$($($alias),+)?], )+ }
                };
            }
            pub(crate) use collect;
            $(
                #[doc = concat!("See [`crate::", stringify!($owner), "::", stringify!($method), "`].")]
                pub(crate) const $id: Primitive = Primitive {
                    id: OpId::$id,
                    name: define_ops!(@key $method $($key)?),
                    aliases: &[$($($alias),+)?],
                    family: OpFamily::$family,
                    kind: OpKind::$kind,
                    param_rule: define_ops!(@param $($side $($binary)?)?),
                    batch_kind: <$crate::primitives::$id as $crate::tensor::batch::BatchRegistration>::BATCH_KIND,
                    jet_kind: <$crate::primitives::$id as $crate::tensor::ad::JetRegistration>::JET_KIND,
                    jvp_kind: $crate::JvpKind::$strategy,
                    ir_kind: $crate::tensor::ops::define_ops!(@staging $output $kind [$($param),*] $($codec)?),
                    host_dtypes:define_ops!(@host $kind $($host)?),
                    eager_dtypes: define_ops!(@eager $kind $($target $eager)?),
                    lowering: define_ops!(@lowering $id $($lower [$($cpu)?] [$($types)?])?),
                    ir: <$crate::primitives::$id as $crate::ir::IrRegistration>::DEFINITION,
                    schema: OpSchema {
                        inputs: OpArity::$arity($($count),+),
                        output: OpOutput::$output,
                        parameters: &[$(stringify!($param)),*],
                    },
                    method: concat!(stringify!($owner), "::", stringify!($method)),
                    infer_fn: define_ops!(@infer $rule $($source)?),
                };
            )+
        }
    };
}

pub(crate) use define_ops;

// Generate the typed public wrapper and its result type.
macro_rules! forward {
    ([] $($rest:tt)*) => {};
    ([auto] Kernel $(#[$doc:meta])* $id:ident $method:ident Fixed($n:tt) $out:ident $params:tt) => {
        $crate::tensor::ops::definition::forward!(@method [$(#[$doc])*] $id $method $n $out $params);
    };
    (@pack $one:tt) => { $one };
    (@pack $($many:tt),*) => { ($($many),*) };
    // Keep scalar parameters generic until validation.
    (@impl [$($doc:tt)*] $id:ident $method:ident $n:literal $out:ident
        [$($generic:ident)?] [$x:ident $(, $rhs:ident)*] [$($p:ident: $ty:ty),*]) => {
        impl $crate::Tensor {
            $($doc)*
            pub fn $method $(<$generic: $crate::TensorElement>)?(
                &self, $($rhs: &Self,)* $($p: $ty),*
            ) -> $crate::Result<$crate::tensor::ops::special::declare!(@output $out)> {
                $crate::bind($crate::primitives::$id, [self $(, $rhs)*], $crate::tensor::ops::definition::forward!(@pack $($p),*))
            }
        }
        impl $(<$generic: $crate::TensorElement>)?
            $crate::tensor::ops::Eager<[&$crate::Tensor; $n], $crate::tensor::ops::definition::forward!(@pack $($ty),*)> for $crate::primitives::$id
        {
            type Output = $crate::tensor::ops::special::declare!(@output $out);
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [dim]) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 $out [] [this] [dim: usize]);
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [dims,keepdim,correction]) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 $out [] [this] [dims: &[isize], keepdim: bool, correction: usize]);
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident []) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 $out [] [this] []);
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor []) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 2 Tensor [] [this, rhs] []);
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [dim]) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 2 Tensor [] [this, other] [dim: usize]);
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 3 Tensor [dim]) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 3 Tensor [] [this, indexes, source] [dim: usize]);
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims]) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [] [this] [dims: &[usize]]);
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims,keepdim]) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [] [this] [dims: &[isize], keepdim: bool]);
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dim,correction]) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [] [this] [dim: usize, correction: usize]);
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [$scalar:ident]) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [T] [this] [$scalar: T]);
    };
}
pub(crate) use forward;

// Public operation selectors use the same variant names as their definitions.
macro_rules! op_enum {
    ($(#[$doc:meta])* pub enum $kind:ident { $($variant:ident),+ $(,)? }) => {
        $(#[$doc])*
        pub enum $kind { $($variant),+ }
        impl From<$kind> for $crate::OpId {
            fn from(op: $kind) -> Self {
                match op { $($kind::$variant => Self::$variant,)+ }
            }
        }
    };
}
pub(super) use op_enum;
