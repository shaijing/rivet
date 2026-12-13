use rivet_core::{RandomKey, Result, Tensor};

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
