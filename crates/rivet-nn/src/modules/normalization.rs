use crate::state::layer_state;
use crate::{Module, invalid};
use rivet_core::{DType, Device, Result, Tensor};

#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub(crate) training: bool,
    normalized_shape: Vec<usize>,
    eps: f64,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
}

impl LayerNorm {
    pub fn new(
        normalized_shape: Vec<usize>,
        eps: f64,
        affine: bool,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if normalized_shape.is_empty() || normalized_shape.contains(&0) {
            return Err(invalid(
                "LayerNorm",
                "normalized shape must contain positive dimensions",
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(invalid(
                "LayerNorm",
                "epsilon must be finite and nonnegative",
            ));
        }
        let (weight, bias) = if affine {
            let shape = normalized_shape.as_slice();
            (
                Some(Tensor::ones(shape, dtype, device)?.require_grad()?),
                Some(Tensor::zeros(shape, dtype, device)?.require_grad()?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            training: true,
            normalized_shape,
            eps,
            weight,
            bias,
        })
    }
}

impl Module for LayerNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.layer_norm(
            &self.normalized_shape,
            self.weight.as_ref(),
            self.bias.as_ref(),
            self.eps,
        )
    }
}

layer_state!(LayerNorm, [], [weight, bias]);
