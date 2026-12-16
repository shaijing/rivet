//! Storage conversion, copying and device transfers.
use crate::OpParams;

cpu_kernels! { KERNELS;
    ALL => [
        Copy: Structured(unary, copy),
        Cast: Structured(cast, to_dtype),
        CopyManyTo: Output(|xs, OpParams::Device(device)|
            xs.iter().map(|x| x.copy_to(device)).collect::<crate::Result<Vec<_>>>()),
        Contiguous: Structured(unary, contiguous),
        ForceContiguous: Structured(unary, force_contiguous),
        ToDevice: Structured(|[x], OpParams::Device(device), _shape|
            x.to_device(device)),
        CopyTo: Structured(|[x], OpParams::Device(device), _shape|
            x.copy_to(device)),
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
