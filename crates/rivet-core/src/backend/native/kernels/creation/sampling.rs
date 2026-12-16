use crate::OpParams;

cpu_kernels! { KERNELS;
    ALL => [
        Multinomial: Factory(|[x], OpParams::Multinomial { samples, replacement }, Some(rng)|
            x.multinomial(*samples, *replacement, rng)),
        Categorical: Composite,
    ],
}
