use crate::OpParams;

cpu_kernels! { KERNELS;
    ALL => [
        Histogram: Output(|xs, OpParams::Histogram { bins, range }|
            xs[0].histogram(*bins, *range, xs.get(1).copied())),
        UniqueWithCounts: Output(unary, unique_with_counts),
    ],
    INTEGERS => [
        BinCount: Structured(|xs, OpParams::BinCount { minlength, max_bins }, _shape|
            xs[0].bincount(*minlength, xs.get(1).copied(), *max_bins)),
    ],
}
