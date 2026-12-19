use super::special;
use crate::tensor::ops::Eager;
use crate::{Error, Result, Tensor};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Join;
    276: Cat => Tensor::cat, Kernel, Variadic(1) -> Tensor [dim] => join, Join jvp(Linear) ir(Axis "rivet.cat") lowering(StableHlo, host shared(all));
    277: Stack => Tensor::stack, Kernel, Variadic(1) -> Tensor [dim] => join, Join jvp(Linear) ir(Axis "rivet.stack") lowering(Decomposition, host shared(all));
}

impl Tensor {
    pub fn cat(tensors: &[&Self], dim: usize) -> Result<Self> {
        bind(primitives::Cat, tensors, dim)
    }

    pub fn stack(tensors: &[&Self], dim: usize) -> Result<Self> {
        bind(primitives::Stack, tensors, dim)
    }
}

fn check_axis(tensors: &[&Tensor], dim: usize, stack: bool) -> Result<()> {
    let rank = tensors.first().ok_or(Error::EmptyTensorList)?.rank() + usize::from(stack);
    if dim >= rank {
        return Err(Error::InvalidConcatDim { dim, rank });
    }
    Ok(())
}

impl Eager<&[&Tensor], usize> for primitives::Cat {
    type Output = Tensor;

    fn eager(self, tensors: &[&Tensor], dim: usize) -> Result<Self::Output> {
        check_axis(tensors, dim, false)?;
        special::join::<markers::Cat>(tensors, dim as isize)
    }
}

impl Eager<&[&Tensor], usize> for primitives::Stack {
    type Output = Tensor;

    fn eager(self, tensors: &[&Tensor], dim: usize) -> Result<Self::Output> {
        check_axis(tensors, dim, true)?;
        special::join::<markers::Stack>(tensors, dim as isize)
    }
}
