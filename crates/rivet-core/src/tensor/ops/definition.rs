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
    (@binding Kernel $output:ident $id:ident $method:ident $rule:ident [$($param:ident),*] Typed($kind:ident)) => {
        $crate::tensor::ops::execute::bind!($id, $method, $rule, Typed($kind) [$($param),*])
    };
    (@binding View $output:ident $id:ident $method:ident $rule:ident $params:tt $sig:ident) => {
        $crate::tensor::ops::execute::bind!(@view $output $id $method $sig)
    };
    (@binding Composite $output:ident $id:ident $method:ident $rule:ident $params:tt $sig:ident) => {
        $crate::tensor::ops::execute::bind!(@composite $output $id $method $sig)
    };
    (@binding $kind:ident $output:ident $id:ident $method:ident $rule:ident $params:tt $($exec:tt)+) => {
        $crate::tensor::ops::execute::bind!($id, $method, $rule, $($exec)+)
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
                    define_ops!(@binding $kind $output $id $method $rule [$($param),*] $exec $(($policy))?);
            )+
        }
    };
}

pub(crate) use define_ops;

// Generate only forwarding methods. Operations with their own implementation
// (including composites called by a method binding) must not recurse into apply.
macro_rules! forward {
    ([] $($rest:tt)*) => {};
    ([auto] Kernel $(#[$doc:meta])* $id:ident $method:ident Fixed($n:tt) $out:ident $params:tt $($exec:tt)+) => {
        impl $crate::Tensor {
            $crate::tensor::ops::definition::forward!(@method [$(#[$doc])*] $id $method $n $out $params $($exec)+);
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [] Typed($kind:ident)) => {
        $($doc)*
        pub fn $method(&self) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            $crate::tensor::ops::typed::execute::<markers::$id>([self], ())
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [] Typed($kind:ident)) => {
        $($doc)*
        pub fn $method(&self, rhs: &Self) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            $crate::tensor::ops::typed::execute::<markers::$id>([self, rhs], ())
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [dim] Typed($kind:ident)) => {
        $($doc)*
        pub fn $method(&self, dim: usize) -> $crate::Result<$crate::tensor::ops::definition::forward!(@output $out)> {
            let _scope = defs::$id.enter();
            self.dim(dim)?;
            $crate::tensor::ops::typed::execute::<markers::$id>([self], dim as isize)
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [dims,keepdim,correction] Typed(Reduction)) => {
        $($doc)*
        pub fn $method(&self, dims: &[isize], keepdim: bool, correction: usize) -> $crate::Result<$crate::tensor::ops::definition::forward!(@output $out)> {
            let _scope = defs::$id.enter();
            $crate::tensor::ops::typed::execute::<markers::$id>([self], (dims, keepdim, correction))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [] Structured) => {
        $($doc)*
        pub fn $method(&self) -> $crate::Result<$crate::tensor::ops::special::declare!(@output $out)> {
            let _scope = defs::$id.enter();
            $crate::tensor::ops::special::output::<markers::$id>(&[self], &$crate::OpParams::None)
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [] Structured) => {
        $($doc)*
        pub fn $method(&self, rhs: &Self) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            $crate::tensor::ops::special::output::<markers::$id>(&[self, rhs], &$crate::OpParams::None)
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [dim] Structured) => {
        $($doc)*
        pub fn $method(&self, other: &Self, dim: usize) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            self.dim(dim)?;
             $crate::tensor::ops::special::output::<markers::$id>(&[self, other], &$crate::OpParams::Dim(dim as isize))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [dim] Typed(Axis)) => {
        $($doc)*
        pub fn $method(&self, other: &Self, dim: usize) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            self.dim(dim)?;
            $crate::tensor::ops::typed::execute::<markers::$id>([self, other], dim as isize)
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 3 Tensor [dim] Structured) => {
        $($doc)*
        pub fn $method(&self, indexes: &Self, source: &Self, dim: usize) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            self.dim(dim)?;
            $crate::tensor::ops::special::output::<markers::$id>(&[self, indexes, source], &$crate::OpParams::Dim(dim as isize))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [$scalar:ident] Typed(Point)) => {
        $($doc)*
        pub fn $method<T: $crate::TensorElement>(&self, $scalar: T) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            $crate::tensor::ops::typed::execute::<markers::$id>([self], $crate::OpScalar::new($scalar)?)
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims] Structured) => {
        $($doc)*
        pub fn $method(&self, dims: &[usize]) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            for &dim in dims { self.dim(dim)?; }
            let dims = dims.iter().map(|&i| i as isize).collect();
            $crate::tensor::ops::special::output::<markers::$id>(&[self], &$crate::OpParams::Dims(dims))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims] Typed(Reduction)) => {
        $($doc)*
        pub fn $method(&self, dims: &[usize]) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            for &dim in dims { self.dim(dim)?; }
            let dims: Vec<_> = dims.iter().map(|&i| i as isize).collect();
            $crate::tensor::ops::typed::execute::<markers::$id>([self], &dims)
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims,keepdim] Typed(Reduction)) => {
        $($doc)*
        pub fn $method(&self, dims: &[isize], keepdim: bool) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            $crate::tensor::ops::typed::execute::<markers::$id>([self], (dims, keepdim))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dim,correction] Typed(Reduction)) => {
        $($doc)*
        pub fn $method(&self, dim: usize, correction: usize) -> $crate::Result<Self> {
            let _scope = defs::$id.enter();
            self.dim(dim)?;
            $crate::tensor::ops::typed::execute::<markers::$id>([self], (dim as isize, correction))
        }
    };
    (@output Tensor) => { Self };
    (@output Pair) => { (Self, Self) };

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
