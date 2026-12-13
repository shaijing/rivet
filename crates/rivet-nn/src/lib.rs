//! Trainable layers built on Rivet tensors and eager autograd.

mod activation;
mod container;
mod convolution;
mod dropout;
mod embedding;
mod linear;
mod loss;
mod normalization;
mod pooling;
mod state;

pub use activation::Activation;
pub use container::Sequential;
pub use convolution::{Conv, Conv1d, Conv2d, ConvTranspose1d, ConvTranspose2d};
pub use dropout::Dropout;
pub use embedding::Embedding;
pub use linear::{Linear, linear};
pub use loss::{Reduction, cross_entropy, l1_loss, mse_loss};
pub use normalization::LayerNorm;
pub use pooling::{AdaptiveAvgPool2d, AdaptiveMaxPool2d, AvgPool2d, MaxPool2d};
pub use rivet_core::{ConvOptions, Pool2dOptions, SpatialLayout};

pub use state::{IncompatibleKeys, LoadStateError, StateDict, StatefulModule};

use rivet_core::{Error, RandomKey, Result, Tensor};

/// A layer that maps one tensor to another.
pub trait Module {
    fn forward(&self, input: &Tensor) -> Result<Tensor>;
}

/// A layer with explicit training mode and randomness.
pub trait ModuleT {
    fn forward_t(&self, input: &Tensor, training: bool, key: RandomKey) -> Result<Tensor>;
}

impl<M: Module> ModuleT for M {
    fn forward_t(&self, input: &Tensor, _: bool, _: RandomKey) -> Result<Tensor> {
        self.forward(input)
    }
}

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}
