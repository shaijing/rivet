use super::{OpFamily, OpId, OpKind, OpSchema};

/// A registered operation and its primary Rust entry point.
#[derive(Clone, Copy, Debug)]
pub struct OpDef {
    pub id: OpId,
    pub name: &'static str,
    /// Alternate lookup keys sharing this definition and execution binding.
    pub aliases: &'static [&'static str],
    pub family: OpFamily,
    pub kind: OpKind,
    pub schema: OpSchema,
    pub method: &'static str,
    pub(crate) binding: super::execute::Binding,
    pub(crate) infer_fn: super::infer::InferFn,
}

/// Device-specific capabilities paired with the canonical definition.
#[derive(Clone, Copy, Debug)]
pub struct OpInfo {
    pub definition: &'static OpDef,
    pub kernel: Option<&'static crate::KernelDef>,
    pub supported_dtypes: &'static [crate::DType],
}

// "as" selects the canonical registry key. Aliases only affect name lookup.
macro_rules! define_ops {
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
        #[allow(non_upper_case_globals)]
        #[deny(dead_code)]
        pub(crate) mod defs {
            use $crate::tensor::ops::{OpArity, OpDef, OpFamily, OpId, OpKind, OpOutput, OpSchema, define_ops};
            // Pass the local declarations to the registry without a second list of IDs.
            macro_rules! collect {
                ($next:ident, $state:tt) => {
                    $next! { $state $( $slot: $id [$($($alias),+)?], )+ }
                };
            }
            pub(crate) use collect;
            $(
                #[doc = concat!("See [`crate::", stringify!($owner), "::", stringify!($method), "`].")]
                pub(crate) const $id: OpDef = OpDef {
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
                    binding: $crate::tensor::ops::execute::bind!($id, $method, $rule, $exec $(($policy))?),
                    infer_fn: define_ops!(@infer $rule $($source)?),
                };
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
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [] $($exec:tt)+) => {
        $($doc)*
        pub fn $method(&self) -> $crate::Result<Self> {
            Self::apply_tensor($crate::OpId::$id, &[self])
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [] $($exec:tt)+) => {
        $($doc)*
        pub fn $method(&self, rhs: &Self) -> $crate::Result<Self> {
            Self::apply_tensor($crate::OpId::$id, &[self, rhs])
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 2 Tensor [dim] $exec:ident) => {
        $($doc)*
        pub fn $method(&self, other: &Self, dim: usize) -> $crate::Result<Self> {
            self.dim(dim)?;
            Self::apply_one($crate::OpId::$id, &[self, other], &$crate::OpParams::Dim(dim as isize))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 3 Tensor [dim] Structured) => {
        $($doc)*
        pub fn $method(&self, indexes: &Self, source: &Self, dim: usize) -> $crate::Result<Self> {
            self.dim(dim)?;
            Self::apply_one($crate::OpId::$id, &[self, indexes, source], &$crate::OpParams::Dim(dim as isize))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [$scalar:ident] Native) => {
        $($doc)*
        pub fn $method<T: $crate::TensorElement>(&self, $scalar: T) -> $crate::Result<Self> {
            Self::apply_one($crate::OpId::$id, &[self], &$crate::OpParams::Scalar($crate::OpScalar::new($scalar)?))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [dim] $exec:ident) => {
        $($doc)*
        pub fn $method(&self, dim: usize) -> $crate::Result<$crate::tensor::ops::definition::forward!(@output $out)> {
            self.dim(dim)?;
            $crate::tensor::ops::definition::forward!(@call $out $id self, Dim(dim as isize))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims] $($exec:tt)+) => {
        $($doc)*
        pub fn $method(&self, dims: &[usize]) -> $crate::Result<Self> {
            for &dim in dims { self.dim(dim)?; }
            Self::apply_one($crate::OpId::$id, &[self], &$crate::OpParams::Dims(dims.iter().map(|&i| i as isize).collect()))
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dims,keepdim] $($exec:tt)+) => {
        $($doc)*
        pub fn $method(&self, dims: &[isize], keepdim: bool) -> $crate::Result<Self> {
            Self::apply_one($crate::OpId::$id, &[self], &$crate::OpParams::DimsKeep { dims: dims.to_vec(), keepdim })
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 Tensor [dim,correction] Planned) => {
        $($doc)*
        pub fn $method(&self, dim: usize, correction: usize) -> $crate::Result<Self> {
            self.dim(dim)?;
            Self::apply_one($crate::OpId::$id, &[self], &$crate::OpParams::Correction { dim: dim as isize, correction })
        }
    };
    (@method [$($doc:tt)*] $id:ident $method:ident 1 $out:ident [dims,keepdim,correction] Planned) => {
        $($doc)*
        pub fn $method(&self, dims: &[isize], keepdim: bool, correction: usize) -> $crate::Result<$crate::tensor::ops::definition::forward!(@output $out)> {
            $crate::tensor::ops::definition::forward!(@call $out $id self, Stats { dims: dims.to_vec(), keepdim, correction })
        }
    };
    (@output Tensor) => { Self };
    (@output Pair) => { (Self, Self) };
    (@call Tensor $id:ident $x:ident, $($args:tt)+) => {
        Self::apply_one($crate::OpId::$id, &[$x], &$crate::OpParams::$($args)+)
    };
    (@call Pair $id:ident $x:ident, $($args:tt)+) => {
        Self::apply_pair($crate::OpId::$id, &[$x], &$crate::OpParams::$($args)+)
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
