use rivet_core::{Result, Tensor};

use crate::{Module, state::layer_state};

/// Flatten the inclusive range of axes. Negative indices count from the end.
#[derive(Debug, Clone, Copy)]
pub struct Flatten {
    start_dim: isize,
    end_dim: isize,
    training: bool,
}

impl Flatten {
    pub fn new(start_dim: isize, end_dim: isize) -> Self {
        Self {
            start_dim,
            end_dim,
            training: true,
        }
    }
}

impl Default for Flatten {
    fn default() -> Self {
        Self::new(1, -1)
    }
}

impl Module for Flatten {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.flatten(
            input.normalize_axis(self.start_dim)?,
            input.normalize_axis(self.end_dim)?,
        )
    }
}

layer_state!(Flatten, [], []);
