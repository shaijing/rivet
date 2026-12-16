use crate::OpParams;
use crate::tensor::ops::with_op_scalar;

cpu_kernels! { KERNELS;
    ALL => [
        PadSequence: Structured(|xs, OpParams::PadSequence { fill, side }, _shape|
            with_op_scalar!(*fill, |v| crate::Tensor::pad_sequence(xs, v, *side))),
        MaskedSum: Structured(|[x, mask], OpParams::MaskedReduction { dims, keepdim }, _shape|
            x.masked_sum(mask, dims.as_deref(), *keepdim)),
        MaskedMean: Structured(|[x, mask], OpParams::MaskedReduction { dims, keepdim }, _shape|
            x.masked_mean(mask, dims.as_deref(), *keepdim)),
    ],
    INTEGERS => [
        LengthsToMask: Structured(|[x], OpParams::LengthsToMask { max_len, side }, _shape|
            x.lengths_to_mask(*max_len, *side)),
    ],
}
