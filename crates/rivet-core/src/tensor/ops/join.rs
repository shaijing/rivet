use crate::{Error, Result, Shape, Storage, Tensor};

crate::tensor::ops::define_ops! { Join;
    Cat => Tensor::cat, Kernel, Variadic(1) -> Tensor [dim] => join, join;
    Stack => Tensor::stack, Kernel, Variadic(1) -> Tensor [dim] => join, join;
}

impl Tensor {
    pub fn cat(tensors: &[&Self], dim: usize) -> Result<Self> {
        let first = tensors.first().ok_or(Error::EmptyTensorList)?;
        let rank = first.rank();
        if dim >= rank {
            return Err(Error::InvalidConcatDim { dim, rank });
        }

        let mut output_dims = first.dims().to_vec();
        output_dims[dim] = 0;
        for tensor in tensors {
            if tensor.rank() != rank {
                return Err(Error::ShapeMismatchBinary {
                    lhs: first.dims().to_vec(),
                    rhs: tensor.dims().to_vec(),
                });
            }
            if tensor.dtype() != first.dtype() {
                return Err(Error::DTypeMismatch {
                    lhs: first.dtype(),
                    rhs: tensor.dtype(),
                });
            }
            if !tensor.device().same_device(first.device()) {
                return Err(Error::DeviceMismatch);
            }
            for axis in 0..rank {
                if axis != dim && tensor.dims()[axis] != first.dims()[axis] {
                    return Err(Error::ShapeMismatchBinary {
                        lhs: first.dims().to_vec(),
                        rhs: tensor.dims().to_vec(),
                    });
                }
            }
            output_dims[dim] = output_dims[dim]
                .checked_add(tensor.dims()[dim])
                .ok_or(Error::StorageOutOfBounds)?;
        }

        Self::join(tensors, output_dims, dim)
    }

    // Both operations concatenate whole runs after each shared prefix.
    // For stack the inserted axis is implicit, including at the end.
    fn join(tensors: &[&Self], output_dims: Vec<usize>, dim: usize) -> Result<Self> {
        let inputs: Vec<_> = tensors.iter().map(|t| (t.storage(), t.layout())).collect();
        let output_shape = Shape::from(output_dims);
        let storage = if dim == 0 {
            Storage::stack_dim0(&inputs, &output_shape)?
        } else {
            Storage::cat(&inputs, &output_shape, dim)?
        };
        Self::from_exact_owned_storage(storage, output_shape)
    }

    pub fn stack(tensors: &[&Self], dim: usize) -> Result<Self> {
        let first = tensors.first().ok_or(Error::EmptyTensorList)?;
        if dim > first.rank() {
            return Err(Error::InvalidConcatDim {
                dim,
                rank: first.rank() + 1,
            });
        }

        for tensor in &tensors[1..] {
            if tensor.shape() != first.shape() {
                return Err(Error::ShapeMismatchBinary {
                    lhs: first.dims().to_vec(),
                    rhs: tensor.dims().to_vec(),
                });
            }
            if tensor.dtype() != first.dtype() {
                return Err(Error::DTypeMismatch {
                    lhs: first.dtype(),
                    rhs: tensor.dtype(),
                });
            }
            if !tensor.device().same_device(first.device()) {
                return Err(Error::DeviceMismatch);
            }
        }
        let mut output_dims = Vec::with_capacity(first.rank() + 1);
        output_dims.extend_from_slice(&first.dims()[..dim]);
        output_dims.push(tensors.len());
        output_dims.extend_from_slice(&first.dims()[dim..]);
        Self::join(tensors, output_dims, dim)
    }
}
