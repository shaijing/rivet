use crate::OpParams;
use crate::tensor::ops::with_op_scalar;
use crate::{PrimitiveOp, primitives};

cpu_kernels! { KERNELS;
    ALL => [
        PadSequence: Output(|xs, OpParams::PadSequence { fill, side }|
            with_op_scalar!(*fill, |v| primitives::PadSequence.eager(xs, (v, *side)))),
        MaskedSum: Structured(|[x, mask], OpParams::MaskedReduction { dims, keepdim }, _shape|
            primitives::MaskedSum.eager([x, mask], (dims.as_deref(), *keepdim))),
        MaskedMean: Structured(|[x, mask], OpParams::MaskedReduction { dims, keepdim }, _shape|
            primitives::MaskedMean.eager([x, mask], (dims.as_deref(), *keepdim))),
    ],
    INTEGERS => [
        LengthsToMask: Structured(|[x], OpParams::LengthsToMask { max_len, side }, _shape|
            primitives::LengthsToMask.eager([x], (*max_len, *side))),
    ],
}
