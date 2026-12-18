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
    (@binding Kernel $output:ident $id:ident $rule:ident [$($param:ident),*] Typed($kind:ident)) => {
        $crate::tensor::ops::execute::adapter!($id, $rule, Typed($kind) [$($param),*])
    };
    (@binding View $output:ident $id:ident $rule:ident $params:tt $sig:ident) => {
        $crate::tensor::ops::execute::adapter!(@view $output $id $sig)
    };
    (@binding Composite $output:ident $id:ident $rule:ident $params:tt $sig:ident) => {
        $crate::tensor::ops::execute::adapter!(@composite $output $id $sig)
    };
    (@binding $kind:ident $output:ident $id:ident $rule:ident $params:tt $($exec:tt)+) => {
        $crate::tensor::ops::execute::adapter!($id, $rule, $($exec)+)
    };
    (@infer $rule:ident) => { $crate::tensor::ops::infer::$rule };
    (@infer $rule:ident $source:ident) => {
        |ctx| $crate::tensor::ops::infer::$rule(ctx, $crate::OpId::$source)
    };
    (@key $method:ident) => { stringify!($method) };
    (@key $method:ident $key:literal) => { $key };
    ($family:ident; $($(#[$doc:meta])* $slot:literal: $id:ident => $owner:ident::$method:ident $(as $key:literal)? $(aliases [$($alias:literal),+])?,
        $kind:ident, $arity:ident($($count:tt),+) -> $output:ident [$($param:ident),*] => $rule:ident $(($source:ident))?, $exec:ident $(($policy:ident))? $(, $forward:ident)?;)+) => {
        $(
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
        #[allow(non_upper_case_globals)]
        pub(crate) mod bindings {
            use $crate::tensor::ops::define_ops;
            $(
                pub(crate) const $id: $crate::tensor::ops::execute::Binding =
                    define_ops!(@binding $kind $output $id $rule [$($param),*] $exec $(($policy))?);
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
            $crate::PrimitiveOp<[&$crate::Tensor; $n], $crate::tensor::ops::definition::forward!(@pack $($ty),*)> for $crate::primitives::$id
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
