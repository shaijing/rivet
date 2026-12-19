use crate::OpParams;

host_kernels! { KERNELS;
    RNG_STATE => [
        RngRand: Composite, RngRandn: Composite, RngRandint: Composite,
        RngRandperm: Composite, RngMultinomial: Composite,
    ],
    ALL => [
        Multinomial: Factory(|[x], OpParams::Multinomial { samples, replacement }, Some(rng)|
            x.host_multinomial(*samples, *replacement, rng)),
        Categorical: Composite,
    ],
}
