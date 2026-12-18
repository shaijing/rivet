//! Storage conversion, copying and device transfers.
use crate::OpParams;
use crate::{PrimitiveOp, primitives};

cpu_kernels! { KERNELS;
    ALL => [
        Copy: Structured(unary),
        Cast: Structured(cast),
        CopyManyTo: Output(|xs, OpParams::Device(device)|
            xs.iter().map(|x| primitives::CopyTo.eager([x], device)).collect::<crate::Result<Vec<_>>>()),
        Contiguous: Structured(unary),
        ForceContiguous: Structured(unary),
        ToDevice: Structured(|[x], OpParams::Device(device), _shape|
            primitives::ToDevice.eager([x], device)),
        CopyTo: Structured(|[x], OpParams::Device(device), _shape|
            primitives::CopyTo.eager([x], device)),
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
