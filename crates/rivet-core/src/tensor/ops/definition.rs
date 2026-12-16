use super::{OpFamily, OpId, OpKind, OpSchema};

/// A registered operation and its primary Rust entry point.
#[derive(Clone, Copy, Debug)]
pub struct OpDef {
    pub id: OpId,
    pub name: &'static str,
    pub family: OpFamily,
    pub kind: OpKind,
    pub schema: OpSchema,
    pub method: &'static str,
    pub(crate) executor: super::execute::Executor,
    pub(crate) infer_fn: super::infer::InferFn,
}

/// Device-specific capabilities paired with the canonical definition.
#[derive(Clone, Copy, Debug)]
pub struct OpInfo {
    pub definition: &'static OpDef,
    pub kernel: Option<&'static crate::KernelDef>,
    pub supported_dtypes: &'static [crate::DType],
}

// Keep the public key tied to the method unless an explicit alias is supplied.
macro_rules! define_ops {
    (@key $method:ident) => { stringify!($method) };
    (@key $method:ident $key:literal) => { $key };
    ($family:ident; $($id:ident => $owner:ident::$method:ident $(as $key:literal)?,
        $kind:ident, $arity:ident($($count:literal),+) -> $output:ident [$($param:ident),*] => $rule:ident, $exec:ident $(($policy:ident))?;)+) => {
        #[allow(non_upper_case_globals)]
        #[deny(dead_code)]
        pub(crate) mod defs {
            use $crate::tensor::ops::{OpArity, OpDef, OpFamily, OpId, OpKind, OpOutput, OpSchema, define_ops};
            $(
                #[doc = concat!("See [`crate::", stringify!($owner), "::", stringify!($method), "`].")]
                pub(crate) const $id: OpDef = OpDef {
                    id: OpId::$id,
                    name: define_ops!(@key $method $($key)?),
                    family: OpFamily::$family,
                    kind: OpKind::$kind,
                    schema: OpSchema {
                        inputs: OpArity::$arity($($count),+),
                        output: OpOutput::$output,
                        parameters: &[$(stringify!($param)),*],
                    },
                    method: concat!(stringify!($owner), "::", stringify!($method)),
                    executor: $crate::tensor::ops::execute::executor!($id, $method, $rule, $exec $(($policy))?),
                    infer_fn: $crate::tensor::ops::infer::$rule,
                };
            )+
        }
    };
}

pub(crate) use define_ops;
