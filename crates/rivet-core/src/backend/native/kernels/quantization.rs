use crate::OpParams;

cpu_kernels! { KERNELS;
    ALL => [
        ToMask: Structured(unary, to_mask),
    ],
    FLOATS => [
        Quantize: Structured(|[x, scale, zero], OpParams::Quantize { axis }, _shape|
            x.quantize(scale, zero, *axis)),
        QuantizeDynamic: Structured(optional_axis, quantize_dynamic),
    ],
    MASK => [
        Dequantize: Structured(|[x, scale, zero], OpParams::Dequantize { axis, dtype }, _shape|
            x.dequantize(scale, zero, *axis, *dtype)),
    ],
}
