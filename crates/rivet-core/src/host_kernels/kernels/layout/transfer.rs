//! PjrtStorage conversion, copying and device transfers.

host_kernels! { KERNELS;
    ALL => [
        Copy: Structured(Forward),
        Cast: Structured(Forward),
        CopyManyTo: Output(Forward),
        Contiguous: Structured(Forward),
        ForceContiguous: Structured(Forward),
        ToDevice: Structured(Forward),
        CopyTo: Structured(Forward),
        Roll: Composite,
        Repeat: Composite,
        Flatten: Composite,
        FlattenAll: Composite,
        FlattenFrom: Composite,
        FlattenTo: Composite,
        Reshape: Composite,
        ReshapeInfer: Composite,
    ],
}
