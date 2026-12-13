//! Optimizers for training Rivet neural network modules.

pub mod lr_scheduler;
mod sgd;

pub use lr_scheduler::{LearningRate, LrScheduler, Schedule};
pub use sgd::{Sgd, SgdConfig};
