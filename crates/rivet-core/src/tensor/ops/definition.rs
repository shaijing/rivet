use super::{OpFamily, OpId, OpKind, OpSchema};
use crate::DType;

/// A registered operation and its primary Rust entry point.
#[derive(Clone, Copy, Debug)]
pub struct OpDef {
    pub id: OpId,
    pub name: &'static str,
    pub family: OpFamily,
    pub kind: OpKind,
    pub schema: OpSchema,
    pub method: &'static str,
    pub(crate) infer_fn: super::infer::InferFn,
    pub(crate) cpu_dtypes: CpuDTypes,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum CpuDTypes {
    Any,
    Float,
    Int,
    F32F64,
    U8,
}

impl CpuDTypes {
    pub(crate) fn supports(self, dtype: DType) -> bool {
        match self {
            Self::Any => true,
            Self::Float => dtype.is_float(),
            Self::Int => dtype.is_int(),
            Self::F32F64 => matches!(dtype, DType::F32 | DType::F64),
            Self::U8 => dtype == DType::U8,
        }
    }
}

// Keep the public key tied to the method unless an explicit alias is supplied.
macro_rules! define_ops {
    (@key $method:ident) => { stringify!($method) };
    (@key $method:ident $key:literal) => { $key };
    ($family:ident; $($id:ident => $owner:ident::$method:ident $(as $key:literal)?, $types:ident,
        $kind:ident, $arity:ident($($count:literal),+) -> $output:ident [$($param:ident),*] => $rule:ident;)+) => {
        #[allow(non_upper_case_globals)]
        #[deny(dead_code)]
        pub(crate) mod defs {
            use $crate::tensor::ops::{CpuDTypes, OpArity, OpDef, OpFamily, OpId, OpKind, OpOutput, OpSchema, define_ops};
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
                    infer_fn: $crate::tensor::ops::infer::$rule,
                    cpu_dtypes: CpuDTypes::$types,
                };
            )+
        }
    };
}

pub(crate) use define_ops;
