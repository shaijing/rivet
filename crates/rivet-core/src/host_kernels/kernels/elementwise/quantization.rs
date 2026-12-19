host_kernels! { KERNELS;
    ALL => [
        ToMask: Structured(Forward),
    ],
    FLOATS => [
        Quantize: Structured(Forward),
        QuantizeDynamic: Output(Forward),
    ],
    MASK => [
        Dequantize: Structured(Forward),
    ],
}
