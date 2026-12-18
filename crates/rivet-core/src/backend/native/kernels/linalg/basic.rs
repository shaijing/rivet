use crate::OpParams;
use crate::{PrimitiveOp, primitives};

cpu_kernels! { KERNELS;
    ALL => [
        Tril: Structured(|[x], OpParams::Offset(d), _shape|
            primitives::Tril.eager([x], *d)),
        Triu: Structured(|[x], OpParams::Offset(d), _shape|
            primitives::Triu.eager([x], *d)),
        Cross: Structured(|[x, y], OpParams::Dim(dim), _shape|
            primitives::Cross.eager([x, y], crate::tensor::resolve_axis(*dim, x.rank().max(y.rank()))?)),
        Diag: Composite,
        Trace: Composite,
    ],
    FLOATS => [
        VectorNorm: Structured(|[x], OpParams::VectorNorm { dim, p, keepdim }, _shape|
            primitives::VectorNorm.eager([x], (x.normalize_axis(*dim)?, *p, *keepdim))),
        Normalize: Structured(|[x], OpParams::Normalize { dim, p, eps }, _shape|
            primitives::Normalize.eager([x], (x.normalize_axis(*dim)?, *p, *eps))),
        CosineSimilarity: Structured(|[x, y], OpParams::CosineSimilarity { dim, eps }, _shape|
            primitives::CosineSimilarity.eager([x, y], (crate::tensor::resolve_axis(*dim, x.rank().max(y.rank()))?, *eps))),
        Cov: Structured(correction),
    ],
}
