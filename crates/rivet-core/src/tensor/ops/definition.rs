use super::Primitive;

/// Device-specific capabilities paired with the canonical definition.
#[derive(Clone, Copy, Debug)]
pub struct OpInfo {
    pub definition: &'static Primitive,
    pub kernel: Option<&'static crate::KernelDef>,
    pub supported_dtypes: &'static [crate::DType],
}

// "as" selects the canonical registry key. Aliases only affect name lookup.
macro_rules! define_ops {
    (@mode) => { $crate::ir::CpuMode::Shared };
    (@mode cpu) => { $crate::ir::CpuMode::Extended };
    (@mode host) => { $crate::ir::CpuMode::Host };
    (@shared) => { &[] };
    (@shared $group:ident) => { $crate::ir::dtypes::$group };
    (@lowering $id:ident) => { None };
    (@lowering $id:ident $policy:ident [$($cpu:ident)?] [$($types:ident)?]) => {
        Some($crate::LoweringRegistration::of::<$crate::primitives::$id>(
            $crate::tensor::ops::define_ops!(@mode $($cpu)?),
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
    (@signature Typed($kind:ident)) => { Some($crate::KernelSignature::$kind) };
    (@signature NoKernel) => { None };
    (@signature random) => { Some($crate::KernelSignature::Factory) };
    (@signature exclusive $(($policy:ident))?) => { Some($crate::KernelSignature::Exclusive) };
    (@signature Output) => { Some($crate::KernelSignature::Structured) };
    (@signature $kind:ident) => { Some($crate::KernelSignature::$kind) };
    (@infer $rule:ident) => { $crate::tensor::ops::infer::$rule };
    (@infer $rule:ident $source:ident) => {
        |ctx| $crate::tensor::ops::infer::$rule(ctx, $crate::OpId::$source)
    };
    (@key $method:ident) => { stringify!($method) };
    (@key $method:ident $key:literal) => { $key };
    ($family:ident; $($(#[$doc:meta])* $slot:literal: $id:ident => $owner:ident::$method:ident $(as $key:literal)? $(aliases [$($alias:literal),+])?,
        $kind:ident, $arity:ident($($count:tt),+) -> $output:ident [$($param:ident),*] => $rule:ident $(($source:ident))?, $exec:ident $(($policy:ident))? $(, $forward:ident)? jvp($strategy:ident) $(jet($jet:ident))? $(ir($codec:ident $wire:literal) lowering($lower:ident $(kernel($kernel:path))? $(, $cpu:ident)? $(shared($types:ident))? $(=> $emit:ident $(($vendor:ident))?)?))?;)+) => {
        mod ir_ops {
            #[allow(unused_imports)]
            use pliron::builtin::op_interfaces::{NOpdsInterface, NResultsInterface};
            $(
                $crate::ir::declare!($id $arity($($count),+) $output [$($codec $wire)?]);
            )+
        }
        $(
            $(
                impl $crate::backend::xla::HostOp for $crate::primitives::$id {
                    const OP: $crate::OpId = $crate::OpId::$id;
                    $(const ADAPTER: Option<(&'static str,$crate::backend::xla::host_ffi::Adapter)> = Some((stringify!($kernel),$kernel));)?
                    const HOST_TARGET: &'static str = concat!("rivet_host_", stringify!($method), "_v1");
                }
                impl $crate::LoweringRule for $crate::primitives::$id {
                    const RULE: $crate::LoweringPolicy = $crate::LoweringPolicy::$lower;
                    $(
                        $(
                            const VENDOR_TARGETS: Option<(&'static str, &'static str)> = Some((
                                concat!("rivet_cpu_", stringify!($vendor), "_v1"),
                                concat!("rivet_cuda_", stringify!($vendor), "_v1"),
                            ));
                        )?
                        fn lower(call: $crate::ir::LoweringCall<'_, '_>) -> $crate::Result<()> {
                            call.$emit()
                        }
                    )?
                }
            )?
            impl $crate::tensor::ad::JetRegistration for $crate::primitives::$id {
                type Jet = $crate::tensor::ops::define_ops!(@jet $strategy $($jet)?);
            }
            impl $crate::tensor::ad::JvpRegistration for $crate::primitives::$id {
                type Rule = $crate::tensor::ad::$strategy;
            }
            $crate::tensor::ops::definition::forward! {
                [$($forward)?] $kind $(#[$doc])* $id $method $arity($($count),+) $output [$($param),*] $exec $(($policy))?
            }
        )+
        pub(crate) mod markers {
            $(
                $crate::tensor::ops::special::declare!($output $id $arity($($count),+) $exec $(($policy))?);
                $crate::tensor::ops::typed::declare!($output $id $arity($($count),+) [$($param),*] $rule $exec $(($policy))?);
            )+
        }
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
                    jet_kind: <$crate::primitives::$id as $crate::tensor::ad::JetRegistration>::JET_KIND,
                    jvp_kind: $crate::JvpKind::$strategy,
                    ir_kind: $crate::tensor::ops::define_ops!(@staging $output $kind [$($param),*] $($codec)?),
                    lowering: define_ops!(@lowering $id $($lower [$($cpu)?] [$($types)?])?),
                    ir: <$crate::primitives::$id as $crate::ir::IrRegistration>::DEFINITION,
                    schema: OpSchema {
                        inputs: OpArity::$arity($($count),+),
                        output: OpOutput::$output,
                        parameters: &[$(stringify!($param)),*],
                    },
                    method: concat!(stringify!($owner), "::", stringify!($method)),
                    signature: define_ops!(@signature $exec $(($policy))?),
                    infer_fn: define_ops!(@infer $rule $($source)?),
                };
            )+
        }
    };
}

pub(crate) use define_ops;

// Generate the typed public wrapper together with its eager implementation.
macro_rules! forward {
    ([] $($rest:tt)*) => {};
    ([auto] Kernel $(#[$doc:meta])* $id:ident $method:ident Fixed($n:tt) $out:ident $params:tt $($exec:tt)+) => {
        $crate::tensor::ops::definition::forward!(@method [$(#[$doc])*] $id $method $n $out $params $($exec)+);
    };
    (@pack $one:tt) => { $one };
    (@pack $($many:tt),*) => { ($($many),*) };
    // The public method and the eager implementation must agree on argument
    // order and types. Keep scalar parameters generic until eager validation.
    (@impl [$($doc:tt)*] $id:ident $method:ident $n:literal $out:ident
        [$($generic:ident)?] [$x:ident $(, $rhs:ident)*] [$($p:ident: $ty:ty),*] $body:block) => {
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

            #[inline]
            fn eager(
                self, [$x $(, $rhs)*]: [&$crate::Tensor; $n], $crate::tensor::ops::definition::forward!(@pack $($p),*): $crate::tensor::ops::definition::forward!(@pack $($ty),*)
            ) -> $crate::Result<Self::Output> $body
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [] Typed($kind:ident)) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [] [this] [] {
            $crate::tensor::ops::typed::execute::<markers::$id>([this], ())
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [] Typed($kind:ident)) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 2 Tensor [] [this, rhs] [] {
            $crate::tensor::ops::typed::execute::<markers::$id>([this, rhs], ())
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [dim] Typed($kind:ident)) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 $out [] [this] [dim: usize] {
            this.dim(dim)?;
            $crate::tensor::ops::typed::execute::<markers::$id>([this], dim as isize)
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [dims,keepdim,correction] Typed(Reduction)) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 $out [] [this] [dims: &[isize], keepdim: bool, correction: usize] {
            $crate::tensor::ops::typed::execute::<markers::$id>([this], (dims, keepdim, correction))
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [] Structured) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 $out [] [this] [] {
            $crate::tensor::ops::special::output::<markers::$id>(&[this], &$crate::OpParams::None)
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [] Structured) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 2 Tensor [] [this, rhs] [] {
            $crate::tensor::ops::special::output::<markers::$id>(&[this, rhs], &$crate::OpParams::None)
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [dim] Structured) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 2 Tensor [] [this, other] [dim: usize] {
            this.dim(dim)?;
            $crate::tensor::ops::special::output::<markers::$id>(&[this, other], &$crate::OpParams::Dim(dim as isize))
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [dim] Typed(Axis)) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 2 Tensor [] [this, other] [dim: usize] {
            this.dim(dim)?;
            $crate::tensor::ops::typed::execute::<markers::$id>([this, other], dim as isize)
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 3 Tensor [dim] Structured) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 3 Tensor [] [this, indexes, source] [dim: usize] {
            this.dim(dim)?;
            $crate::tensor::ops::special::output::<markers::$id>(&[this, indexes, source], &$crate::OpParams::Dim(dim as isize))
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [$scalar:ident] Typed(Point)) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [T] [this] [$scalar: T] {
            $crate::tensor::ops::typed::execute::<markers::$id>([this], $crate::OpScalar::new($scalar)?)
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims] Structured) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [] [this] [dims: &[usize]] {
            for &dim in dims { this.dim(dim)?; }
            let dims = dims.iter().map(|&i| i as isize).collect();
            $crate::tensor::ops::special::output::<markers::$id>(&[this], &$crate::OpParams::Dims(dims))
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims] Typed(Reduction)) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [] [this] [dims: &[usize]] {
            for &dim in dims { this.dim(dim)?; }
            let dims: Vec<_> = dims.iter().map(|&i| i as isize).collect();
            $crate::tensor::ops::typed::execute::<markers::$id>([this], &dims)
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims,keepdim] Typed(Reduction)) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [] [this] [dims: &[isize], keepdim: bool] {
            $crate::tensor::ops::typed::execute::<markers::$id>([this], (dims, keepdim))
        });
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dim,correction] Typed(Reduction)) => {
        $crate::tensor::ops::definition::forward!(@impl [$($doc)*] $id $method 1 Tensor [] [this] [dim: usize, correction: usize] {
            this.dim(dim)?;
            $crate::tensor::ops::typed::execute::<markers::$id>([this], (dim as isize, correction))
        });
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
