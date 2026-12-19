host_kernels! { KERNELS;
    ALL => [
        Histogram: Output(Forward),
        UniqueWithCounts: Output(Forward),
    ],
    INTEGERS => [
        BinCount: Structured(Forward),
    ],
}
