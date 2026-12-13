//! Stateless neural network operations.

mod linear;
mod loss;

pub use linear::linear;
pub use loss::{Reduction, cross_entropy, l1_loss, mse_loss};
