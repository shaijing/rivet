use crate::OpParams;
use crate::{PrimitiveOp, primitives};

cpu_kernels! { KERNELS;
    ALL => [
        Histogram: Output(|xs, OpParams::Histogram { bins, range }|
            primitives::Histogram.eager((xs[0], xs.get(1).copied()), (*bins, *range))),
        UniqueWithCounts: Output(unary),
    ],
    INTEGERS => [
        BinCount: Structured(|xs, OpParams::BinCount { minlength, max_bins }, _shape|
            primitives::BinCount.eager((xs[0], xs.get(1).copied()), (*minlength, *max_bins))),
    ],
}
