use crate::state::layer_state;
use crate::{Module, functional::linear, invalid};
use rivet_core::{DType, Device, RandomKey, Result, Tensor};

#[derive(Debug, Clone)]
pub struct Linear {
    pub(crate) training: bool,
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    /// Initialize independently from a uniform distribution bounded by
    /// `1 / sqrt(in_features)`. The returned parameters are autograd leaves.
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        dtype: DType,
        device: &Device,
        key: RandomKey,
    ) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(invalid("Linear", "feature counts must be positive"));
        }
        let bound = 1.0 / (in_features as f64).sqrt();
        let initialize = |shape: &[usize], stream| {
            key.fold_in(stream)
                .uniform(shape, dtype, device)?
                .affine(2.0 * bound, -bound)?
                .require_grad()
        };
        Ok(Self {
            training: true,
            weight: initialize(&[out_features, in_features], 0)?,
            bias: bias.then(|| initialize(&[out_features], 1)).transpose()?,
        })
    }
}

impl Module for Linear {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        linear(input, &self.weight, self.bias.as_ref())
    }
}

layer_state!(Linear, [weight], [bias]);
