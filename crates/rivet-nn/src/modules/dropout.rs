use crate::state::layer_state;
use crate::{ModuleT, invalid};
use rivet_core::{DType, RandomKey, Result, Tensor};

#[derive(Debug, Clone, Copy)]
pub struct Dropout {
    pub(crate) training: bool,
    p: f64,
}

impl Dropout {
    /// Apply dropout in the current module mode.
    pub fn forward(&self, input: &Tensor, key: RandomKey) -> Result<Tensor> {
        self.forward_t(input, self.training, key)
    }

    pub fn new(p: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&p) {
            return Err(invalid("Dropout", "probability must be in [0, 1]"));
        }
        Ok(Self { p, training: true })
    }
}

impl ModuleT for Dropout {
    fn forward_t(&self, input: &Tensor, training: bool, key: RandomKey) -> Result<Tensor> {
        if !training || self.p == 0.0 {
            return Ok(input.clone());
        }
        // Use F64 random samples so low precision inputs do not quantize the mask.
        let keep = if self.p == 1.0 {
            Tensor::zeros(input.shape().clone(), DType::U8, input.device())?
        } else {
            key.uniform(input.shape().clone(), DType::F64, input.device())?
                .ge_scalar(self.p)?
        };
        let retained = keep.where_cond(input, &input.zeros_like()?)?;
        if self.p == 1.0 {
            Ok(retained)
        } else {
            retained.affine(1.0 / (1.0 - self.p), 0.0)
        }
    }
}

layer_state!(Dropout, [], []);
