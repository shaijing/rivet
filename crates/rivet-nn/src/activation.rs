use crate::Module;
use rivet_core::{Result, Tensor};

/// Common parameter-free activation layers.
#[derive(Debug, Clone, Copy)]
pub enum Activation {
    Relu,
    Gelu,
    Silu,
    Tanh,
    Sigmoid,
}

impl Module for Activation {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        match self {
            Self::Relu => input.relu(),
            Self::Gelu => input.gelu(),
            Self::Silu => input.silu(),
            Self::Tanh => input.tanh(),
            Self::Sigmoid => input.sigmoid(),
        }
    }
}
