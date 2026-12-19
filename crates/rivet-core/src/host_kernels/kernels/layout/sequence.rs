host_kernels! { KERNELS;
    ALL => [
        PadSequence: Output(Forward),
        MaskedSum: Structured(Forward),
        MaskedMean: Structured(Forward),
    ],
    INTEGERS => [
        LengthsToMask: Structured(Forward),
    ],
}
