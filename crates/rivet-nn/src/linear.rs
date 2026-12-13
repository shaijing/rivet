use crate::{Module, invalid};
use rivet_core::{DType, Device, RandomKey, Result, Tensor};

/// Apply a weight of shape `[out_features, in_features]` along the last axis.
pub fn linear(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let [out_features, in_features] = weight.dims() else {
        return Err(invalid("linear", "weight must have rank two"));
    };
    if input.dims().last() != Some(in_features) {
        return Err(invalid("linear", "input must end in in_features"));
    }
    if bias.is_some_and(|b| b.dims() != [*out_features]) {
        return Err(invalid("linear", "bias must have shape [out_features]"));
    }
    let output = input.broadcast_matmul(&weight.transpose(0, 1)?)?;
    match bias {
        Some(bias) => output.broadcast_add(bias),
        None => Ok(output),
    }
}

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
