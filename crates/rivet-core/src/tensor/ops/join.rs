use super::special;
use crate::{Error, Result, Tensor};

crate::tensor::ops::define_ops! { Join;
    276: Cat => Tensor::cat, Kernel, Variadic(1) -> Tensor [dim] => join, Join;
    277: Stack => Tensor::stack, Kernel, Variadic(1) -> Tensor [dim] => join, Join;
}

impl Tensor {
    pub fn cat(tensors: &[&Self], dim: usize) -> Result<Self> {
        let _scope = defs::Cat.enter();
        check_axis(tensors, dim, false)?;
        special::join::<markers::Cat>(tensors, dim as isize)
    }

    pub fn stack(tensors: &[&Self], dim: usize) -> Result<Self> {
        let _scope = defs::Stack.enter();
        check_axis(tensors, dim, true)?;
        special::join::<markers::Stack>(tensors, dim as isize)
    }
}

fn check_axis(tensors: &[&Tensor], dim: usize, stack: bool) -> Result<()> {
    let rank = tensors.first().ok_or(Error::EmptyTensorList)?.rank() + usize::from(stack);
    if dim >= rank {
        return Err(Error::InvalidConcatDim { dim, rank });
    }
    Ok(())
}
