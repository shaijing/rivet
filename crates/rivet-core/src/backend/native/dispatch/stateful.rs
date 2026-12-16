//! Device-selected factory and exclusive kernels.

use crate::tensor::ops::with_op_scalar;
use crate::{
    Error, ExclusiveOperand, ExclusiveTensor, Generator, OpId, OpParams, OpScalar, Result, Tensor,
};

fn invalid_params(id: OpId) -> Error {
    Error::InvalidArgument {
        op: id.name(),
        reason: "incompatible operation parameters or operand access",
    }
}

// Match all endpoints together, without converting through f64.
macro_rules! endpoints {
    ($id:expr,$a:expr,$b:expr,$step:expr,|$x:ident,$y:ident,$z:ident|$body:expr) => {{
        macro_rules! attempt {
            ($ty:ty,$v:ident) => {
                if let (OpScalar::$v($x), OpScalar::$v($y)) = ($a, $b) {
                    let $z = match $step {
                        Some(OpScalar::$v(v)) => Some(v),
                        Some(_) => return Err(invalid_params($id)),
                        None => None::<$ty>,
                    };
                    return $body;
                }
            };
        }
        use half::{bf16, f16};
        crate::tensor::for_each_dtype!(attempt);
        Err(invalid_params($id))
    }};
}
macro_rules! factories {
    (|$xs:ident,$id:ident,$rng:ident| $($key:ident, $params:pat => $body:expr;)+) => {
        $(
            #[allow(non_snake_case, unused_variables)]
            pub(in crate::backend::native) fn $key(
                $xs: &[&Tensor], params: &OpParams, stream: Option<&mut Generator>
            ) -> Result<Tensor> {
                let $id = OpId::$key;
                let $rng = || stream.ok_or_else(||invalid_params($id));
                match params {
                    $params => $body,
                    _ => Err(invalid_params($id)),
                }
            }
        )+
    }
}
factories! { |xs,id,rng|
    Zeros, OpParams::Factory { shape, dtype, device } => Tensor::zeros(shape, *dtype, device);
    Ones, OpParams::Factory { shape, dtype, device } => Tensor::ones(shape, *dtype, device);
    ZerosLike, OpParams::None => xs[0].zeros_like();
    OnesLike, OpParams::None => xs[0].ones_like();
    FullLike, OpParams::Scalar(v) => with_op_scalar!(*v, |v| xs[0].full_like(v));
    Full, OpParams::Full { value, shape, device } =>
        with_op_scalar!(*value, |v| Tensor::full(v, shape, device));
    Linspace, OpParams::Linspace { start, end, steps, endpoint, device } =>
        endpoints!(id, *start, *end, None::<OpScalar>, |a,b,_s| Tensor::linspace(a,b,*steps,*endpoint,device));
    Arange, OpParams::Arange { start, end, step: None, device } =>
        endpoints!(id, *start, *end, None::<OpScalar>, |a,b,_s| Tensor::arange(a,b,device));
    ArangeStep, OpParams::Arange { start, end, step: Some(step), device } =>
        endpoints!(id, *start, *end, Some(*step), |a,b,s| Tensor::arange_step(a,b,s.ok_or_else(||invalid_params(id))?,device));
    Eye, OpParams::Eye { rows, cols, diagonal, dtype, device } =>
        Tensor::eye(*rows, *cols, *diagonal, *dtype, device);
    Logspace, OpParams::Logspace { start, end, steps, base, endpoint, dtype, device } =>
        Tensor::logspace(*start, *end, *steps, *base, *endpoint, *dtype, device);
    TrilMask, OpParams::TriangleMask { shape, diagonal, device } =>
        Tensor::tril_mask(shape, *diagonal, device);
    TriuMask, OpParams::TriangleMask { shape, diagonal, device } =>
        Tensor::triu_mask(shape, *diagonal, device);
    RandPerm, OpParams::RandPerm { n, device } => Tensor::randperm(*n, device, rng()?);
    RandInt, OpParams::RandInt { low, high, shape, dtype, device } =>
        Tensor::randint(*low, *high, shape, *dtype, device, rng()?);
    Rand, OpParams::Factory { shape, dtype, device } => Tensor::rand(shape, *dtype, device, rng()?);
    Randn, OpParams::Factory { shape, dtype, device } => Tensor::randn(shape, *dtype, device, rng()?);
    RandLike, OpParams::None => xs[0].rand_like(rng()?);
    RandnLike, OpParams::None => xs[0].randn_like(rng()?);
}

macro_rules! exclusive {
    ($key:ident, $other:pat, $params:pat => $fun:ident $(, $arg:expr)*) => {
        #[allow(non_snake_case)]
        pub(in crate::backend::native) fn $key(
            x: &mut ExclusiveTensor, other: ExclusiveOperand<'_>, params: &OpParams,
        ) -> Result<()> {
            let ($other, $params) = (other, params) else {
                return Err(invalid_params(OpId::$key));
            };
            super::linear::linear!(x.dtype, OpId::$key.name(), $fun, x $(, $arg)*)
        }
    };
}
exclusive!(Scale, ExclusiveOperand::None, OpParams::Alpha(a) => update_scale, *a);
exclusive!(Axpy, ExclusiveOperand::Read(y), OpParams::Alpha(a) => update_axpy, *a, y);
exclusive!(Axpby, ExclusiveOperand::Read(y), OpParams::Coefficients { alpha, beta } => update_axpby, *alpha, y, *beta);
exclusive!(CopyFrom, ExclusiveOperand::Read(y), OpParams::None => update_copy, y);
exclusive!(Rotate, ExclusiveOperand::Write(y), OpParams::Rotation { c, s } => update_rotate, y, *c, *s);
exclusive!(Swap, ExclusiveOperand::Write(y), OpParams::None => update_swap, y);
