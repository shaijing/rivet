use crate::OpParams;

cpu_kernels! { KERNELS;
    ALL => [
        Histogram: Structured(|xs, OpParams::Histogram { bins, range }, _shape|
            xs[0].histogram(*bins, *range, xs.get(1).copied())),
        UniqueWithCounts: Structured(unary, unique_with_counts),
    ],
    INTEGERS => [
        BinCount: Structured(|xs, OpParams::BinCount { minlength, max_bins }, _shape|
            xs[0].bincount(*minlength, xs.get(1).copied(), *max_bins)),
    ],
}
