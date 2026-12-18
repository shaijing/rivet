use crate::{OpParams, Tensor};

cpu_kernels! { KERNELS;
    ALL => [
        Full: Factory(Forward),
        Arange: Factory(Forward),
        FullLike: Factory(Forward),
        Eye: Factory(Forward),
        Linspace: Factory(Forward),
        RandPerm: Factory(|[], OpParams::RandPerm { n, device }, Some(rng)|
            Tensor::cpu_randperm(*n, device, rng)),
        TrilMask: Factory(Forward),
        TriuMask: Factory(Forward),
        Zeros: Factory(Forward),
        Ones: Factory(Forward),
        ZerosLike: Factory(Forward),
        OnesLike: Factory(Forward),
        ArangeStep: Factory(Forward),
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
        Logspace: Factory(Forward),
    ],
}
