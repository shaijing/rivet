use crate::OpParams;

cpu_kernels! { KERNELS;
    ALL => [
        Tril: Structured(|[x], OpParams::Offset(d), _shape|
            x.tril(*d)),
        Triu: Structured(|[x], OpParams::Offset(d), _shape|
            x.triu(*d)),
        Cross: Structured(|[x, y], OpParams::Dim(dim), _shape|
            x.cross(y, crate::tensor::resolve_axis(*dim, x.rank().max(y.rank()))?)),
        Diag: Composite,
        Trace: Composite,
    ],
    FLOATS => [
        VectorNorm: Structured(|[x], OpParams::VectorNorm { dim, p, keepdim }, _shape|
            x.vector_norm(x.normalize_axis(*dim)?, *p, *keepdim)),
        Normalize: Structured(|[x], OpParams::Normalize { dim, p, eps }, _shape|
            x.normalize(x.normalize_axis(*dim)?, *p, *eps)),
        CosineSimilarity: Structured(|[x, y], OpParams::CosineSimilarity { dim, eps }, _shape|
            x.cosine_similarity(y, crate::tensor::resolve_axis(*dim, x.rank().max(y.rank()))?, *eps)),
        Cov: Structured(correction, cov),
    ],
}
