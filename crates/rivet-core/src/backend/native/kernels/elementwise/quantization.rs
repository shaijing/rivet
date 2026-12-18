use crate::OpParams;
use crate::{PrimitiveOp, primitives};

cpu_kernels! { KERNELS;
    ALL => [
        ToMask: Structured(unary),
    ],
    FLOATS => [
        Quantize: Structured(|[x, scale, zero], OpParams::Quantize { axis }, _shape|
            primitives::Quantize.eager([x, scale, zero], *axis)),
        QuantizeDynamic: Output(optional_axis),
    ],
    MASK => [
        Dequantize: Structured(|[x, scale, zero], OpParams::Dequantize { axis, dtype }, _shape|
            primitives::Dequantize.eager([x, scale, zero], (*axis, *dtype))),
    ],
}
