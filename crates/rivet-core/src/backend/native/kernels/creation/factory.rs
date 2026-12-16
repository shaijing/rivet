//! CPU factories bind their input, parameter and generator requirements together.
use crate::backend::native::adapter::invalid_params;
use crate::tensor::ops::with_op_scalar;
use crate::{OpParams, OpScalar, Tensor};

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

cpu_kernels! { KERNELS;
    ALL => [
        Full: Factory(|[], OpParams::Full { value, shape, device }, None|
            with_op_scalar!(*value, |v| Tensor::full(v, shape, device))),
        Arange: Factory(|[], OpParams::Arange { start, end, step: None, device }, None, id|
            endpoints!(id, *start, *end, None::<OpScalar>, |a, b, _s|
                Tensor::arange(a, b, device))),
        FullLike: Factory(|[x], OpParams::Scalar(v), None|
            with_op_scalar!(*v, |v| x.full_like(v))),
        Eye: Factory(|[], OpParams::Eye { rows, cols, diagonal, dtype, device }, None|
            Tensor::eye(*rows, *cols, *diagonal, *dtype, device)),
        Linspace: Factory(|[], OpParams::Linspace { start, end, steps, endpoint, device }, None, id|
            endpoints!(id, *start, *end, None::<OpScalar>, |a, b, _s|
                Tensor::linspace(a, b, *steps, *endpoint, device))),
        RandPerm: Factory(|[], OpParams::RandPerm { n, device }, Some(rng)|
            Tensor::cpu_randperm(*n, device, rng)),
        TrilMask: Factory(|[], OpParams::TriangleMask { shape, diagonal, device }, None|
            Tensor::tril_mask(shape, *diagonal, device)),
        TriuMask: Factory(|[], OpParams::TriangleMask { shape, diagonal, device }, None|
            Tensor::triu_mask(shape, *diagonal, device)),
        Zeros: Factory(|[], OpParams::Factory { shape, dtype, device }, None|
            Tensor::zeros(shape, *dtype, device)),
        Ones: Factory(|[], OpParams::Factory { shape, dtype, device }, None|
            Tensor::ones(shape, *dtype, device)),
        ZerosLike: Factory(|[x], OpParams::None, None|
            x.zeros_like()),
        OnesLike: Factory(|[x], OpParams::None, None|
            x.ones_like()),
        ArangeStep: Factory(|[], OpParams::Arange { start, end, step: Some(step), device }, None, id|
            endpoints!(id, *start, *end, Some(*step), |a, b, s|
                Tensor::arange_step(a, b, s.ok_or_else(|| invalid_params(id))?, device))),
        CartesianGrid: Composite,
    ],
    INTEGERS => [
        RandInt: Factory(|[], OpParams::RandInt { low, high, shape, dtype, device }, Some(rng)|
            Tensor::cpu_randint(*low, *high, shape, *dtype, device, rng)),
    ],
    FLOATS => [
        Rand: Factory(|[], OpParams::Factory { shape, dtype, device }, Some(rng)|
            Tensor::cpu_rand(shape, *dtype, device, rng)),
        Randn: Factory(|[], OpParams::Factory { shape, dtype, device }, Some(rng)|
            Tensor::cpu_randn(shape, *dtype, device, rng)),
        RandLike: Factory(|[x], OpParams::None, Some(rng)|
            Tensor::cpu_rand(x.shape(), x.dtype(), x.device(), rng)),
        RandnLike: Factory(|[x], OpParams::None, Some(rng)|
            Tensor::cpu_randn(x.shape(), x.dtype(), x.device(), rng)),
        Logspace: Factory(|[], OpParams::Logspace { start, end, steps, base, endpoint, dtype, device }, None|
            Tensor::logspace(*start, *end, *steps, *base, *endpoint, *dtype, device)),
    ],
}
