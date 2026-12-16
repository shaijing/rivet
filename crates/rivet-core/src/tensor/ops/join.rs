use crate::{Error, OpId, OpParams, Result, Tensor};

crate::tensor::ops::define_ops! { Join;
    276: Cat => Tensor::cat, Kernel, Variadic(1) -> Tensor [dim] => join, Join;
    277: Stack => Tensor::stack, Kernel, Variadic(1) -> Tensor [dim] => join, Join;
}

impl Tensor {
    pub fn cat(tensors: &[&Self], dim: usize) -> Result<Self> {
        Self::join(OpId::Cat, tensors, dim)
    }

    pub fn stack(tensors: &[&Self], dim: usize) -> Result<Self> {
        Self::join(OpId::Stack, tensors, dim)
    }

    fn join(id: OpId, tensors: &[&Self], dim: usize) -> Result<Self> {
        let rank =
            tensors.first().ok_or(Error::EmptyTensorList)?.rank() + usize::from(id == OpId::Stack);
        if dim >= rank {
            return Err(Error::InvalidConcatDim { dim, rank });
        }
        Self::apply_one(id, tensors, &OpParams::Dim(dim as isize))
    }
}
