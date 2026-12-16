//! Capability metadata and static CUDA kernel bindings.
use crate::{DType, KernelDef, KernelSignature, OpId, OpKind};

use super::ALL;
use DType::*;
pub(crate) const FLOAT: &[DType] = &[BF16, F16, F32, F64];

// The same declarations generate device capabilities and opt individual
// marker types into static CUDA dispatch. No runtime operation lookup executes kernels.
macro_rules! cuda_kernels {
    ($($id:ident: $kind:ident($types:ident)),+ $(,)?) => {
        pub(super) fn kernel(op: OpId) -> Option<&'static KernelDef> {
            static KERNELS: &[KernelDef] = &[
                $(KernelDef::new(OpId::$id,$types,KernelSignature::$kind)),+
            ];
            KERNELS.iter().find(|k|k.id==op)
        }

        macro_rules! bind {
            (@types cuda $set:ident) => {
                const CUDA_DTYPES: &'static [$crate::DType] = $crate::backend::cuda::$set;
            };
            (@types run_cuda $set:ident) => {};
            $(($id, $method:ident) => {
                $crate::backend::cuda::bind!(@types $method $types);
                #[inline]
                fn $method(args:<Self as $crate::tensor::ops::typed::KernelSpec>::Args<'_>)
                    -> Option<<Self as $crate::tensor::ops::typed::KernelSpec>::Return> {
                    Some(<cubecl::cuda::CudaDevice as $crate::tensor::ops::typed::Kernel<Self>>::run(args))
                }
            };)+
            ($other:ident, $method:ident)=>{};
        }
        pub(crate) use bind;
    };
}
cuda_kernels! {
    Matmul: Structured(FLOAT),
    Add: Point(ALL), Sub: Point(ALL), Mul: Point(ALL), Div: Point(FLOAT),
    Zeros: Factory(ALL), Ones: Factory(ALL), ZerosLike: Factory(ALL), OnesLike: Factory(ALL),
    Copy: Structured(ALL), Cast: Structured(ALL), CopyManyTo: Structured(ALL),
    Contiguous: Structured(ALL), ForceContiguous: Structured(ALL), ToDevice: Structured(ALL), CopyTo: Structured(ALL),
}

pub(super) fn supported_dtypes(op: OpId) -> &'static [DType] {
    use OpId::*;
    match op {
        BroadcastDiv => FLOAT,
        BroadcastAdd | BroadcastSub | BroadcastMul | Reshape | ReshapeInfer | Flatten
        | FlattenAll | FlattenFrom | FlattenTo => ALL,
        _ if matches!(op.definition().kind, OpKind::View) => ALL,
        _ => kernel(op).map_or(&[], |k| k.dtypes),
    }
}
