use crate::tensor::ops::Eager;
use crate::{Error, Result, Tensor};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Join;
    276: Cat => Tensor::cat, Kernel, Variadic(1) -> Tensor [dim] => join jvp(Linear) batch(View) ir(Axis "rivet.cat") lowering(StableHlo shared(all));
    277: Stack => Tensor::stack, Kernel, Variadic(1) -> Tensor [dim] => join jvp(Linear) batch(View) ir(Axis "rivet.stack") lowering(Decomposition shared(all));
}

impl Tensor {
    pub fn cat(tensors: &[&Self], dim: usize) -> Result<Self> {
        check_axis(tensors, dim, false)?;
        bind(primitives::Cat, tensors, dim)
    }

    pub fn stack(tensors: &[&Self], dim: usize) -> Result<Self> {
        check_axis(tensors, dim, true)?;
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
}
impl Eager<&[&Tensor], usize> for primitives::Stack {
    type Output = Tensor;
}
