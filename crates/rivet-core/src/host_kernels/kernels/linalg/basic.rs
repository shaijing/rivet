host_kernels! { KERNELS;
    ALL => [
        Tril: Structured(Forward),
        Triu: Structured(Forward),
        Cross: Structured(Forward),
        Diag: Composite,
        Trace: Composite,
    ],
    FLOATS => [
        VectorNorm: Structured(Forward),
        Normalize: Structured(Forward),
        CosineSimilarity: Structured(Forward),
        Cov: Structured(Forward),
    ],
}
