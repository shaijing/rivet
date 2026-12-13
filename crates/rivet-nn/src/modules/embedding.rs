use crate::state::layer_state;
use crate::{Module, invalid};
use rivet_core::{DType, Device, RandomKey, Result, Tensor};

#[derive(Debug, Clone)]
pub struct Embedding {
    pub(crate) training: bool,
    pub weight: Tensor,
}

impl Embedding {
    pub fn new(
        num_embeddings: usize,
        embedding_dim: usize,
        dtype: DType,
        device: &Device,
        key: RandomKey,
    ) -> Result<Self> {
        if num_embeddings == 0 || embedding_dim == 0 {
            return Err(invalid(
                "Embedding",
                "embedding dimensions must be positive",
            ));
        }
        Ok(Self {
            training: true,
            weight: key
                .normal([num_embeddings, embedding_dim], dtype, device)?
                .require_grad()?,
        })
    }
}

impl Module for Embedding {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let width = self.weight.dim(1)?;
        let mut shape = input.dims().to_vec();
        shape.push(width);
        self.weight
            .embedding(&input.reshape([input.elem_count()])?)?
            .reshape(shape)
    }
}

layer_state!(Embedding, [weight], []);
