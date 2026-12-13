//! Trainable layers built on Rivet tensors and eager autograd.

pub mod functional;
pub mod models;
pub mod modules;
pub mod optim;
mod state;

pub use functional::{Reduction, cross_entropy, l1_loss, linear, mse_loss};
pub use models::resnet18;
pub use modules::*;
pub use rivet_core::{ConvOptions, Pool2dOptions, SpatialLayout};
pub use state::{IncompatibleKeys, LoadStateError, StateDict, StatefulModule};

use rivet_core::Error;

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}
