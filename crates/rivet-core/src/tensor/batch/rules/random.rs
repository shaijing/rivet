use crate::DType;
use crate::tensor::batch::rules::*;

rule!(RngRand, 1, (&[usize], DType), |[state], (shape, dtype)| {
    state.rng_rand(shape, dtype)
});
rule!(RngRandn, 1, (&[usize], DType), |[state], (shape, dtype)| {
    state.rng_randn(shape, dtype)
});
rule!(
    RngRandint,
    1,
    (i128, i128, &[usize], DType),
    |[state], params| {
        let (lo, hi, shape, dtype) = params;
        state.rng_randint(lo, hi, shape, dtype)
    }
);
rule!(RngRandperm, 1, usize, |[state], n| state.rng_randperm(n));
rule!(
    RngMultinomial,
    2,
    (usize, bool),
    |[state, w], (n, replace)| state.rng_multinomial(w, n, replace)
);
