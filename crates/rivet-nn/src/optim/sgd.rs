use std::collections::BTreeMap;

use rivet_core::{Result, Tensor, TensorId, autograd::no_grad};

use crate::{StateDict, StatefulModule, invalid};

/// Optional SGD features. Weight decay is coupled to the gradient.
#[derive(Clone, Copy, Debug, Default)]
pub struct SgdConfig {
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
}

/// Stochastic gradient descent for one model.
///
/// A step replaces updated parameters with fresh autograd leaves. Read
/// parameters from the module again after stepping. Aliases of the same
/// logical leaf within the module are replaced together.
#[derive(Debug)]
pub struct Sgd {
    lr: f64,
    config: SgdConfig,
    buffers: BTreeMap<TensorId, Tensor>,
}

impl Sgd {
    pub fn new(lr: f64, config: SgdConfig) -> Result<Self> {
        validate_lr(lr)?;
        if [config.momentum, config.dampening, config.weight_decay]
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(invalid(
                "SGD",
                "momentum, dampening, and weight decay must be finite and nonnegative",
            ));
        }
        if config.nesterov && (config.momentum == 0.0 || config.dampening != 0.0) {
            return Err(invalid(
                "SGD",
                "Nesterov requires positive momentum and zero dampening",
            ));
        }
        Ok(Self {
            lr,
            config,
            buffers: BTreeMap::new(),
        })
    }

    pub fn lr(&self) -> f64 {
        self.lr
    }

    pub fn set_lr(&mut self, lr: f64) -> Result<()> {
        validate_lr(lr)?;
        self.lr = lr;
        Ok(())
    }

    /// Clear gradients on the module's current leaves.
    pub fn zero_grad(&self, module: &dyn StatefulModule) -> Result<()> {
        for parameter in module.named_parameters().values() {
            parameter.zero_grad()?;
        }
        Ok(())
    }

    /// Update parameters with accumulated gradients, returning the number of
    /// distinct leaves updated. A failed step commits neither parameter nor
    /// momentum changes.
    pub fn step(&mut self, module: &mut dyn StatefulModule) -> Result<usize> {
        let mut updates = BTreeMap::<TensorId, Option<Tensor>>::new();
        let mut replacements = StateDict::new();
        let mut next_buffers = BTreeMap::new();

        no_grad(|| -> Result<()> {
            for (name, parameter) in module.named_parameters() {
                if !parameter.requires_grad() {
                    continue;
                }
                if !parameter.is_leaf() {
                    return Err(invalid(
                        "SGD",
                        "trainable parameters must be autograd leaves",
                    ));
                }
                let id = parameter.id();
                let replacement = match updates.entry(id) {
                    std::collections::btree_map::Entry::Occupied(existing) => existing.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let buffer = self.buffers.get(&id);
                        let updated = if let Some(gradient) = parameter.grad()? {
                            let (updated, momentum) = self.update(&parameter, &gradient, buffer)?;
                            if let Some(momentum) = momentum {
                                next_buffers.insert(updated.id(), momentum);
                            }
                            Some(updated)
                        } else {
                            if let Some(buffer) = buffer {
                                next_buffers.insert(id, buffer.clone());
                            }
                            None
                        };
                        entry.insert(updated)
                    }
                };
                if let Some(replacement) = replacement {
                    replacements.insert(name, replacement.clone());
                }
            }
            Ok(())
        })?;

        let count = updates.values().filter(|value| value.is_some()).count();
        module.apply_state(replacements);
        self.buffers = next_buffers;
        Ok(count)
    }

    fn update(
        &self,
        parameter: &Tensor,
        gradient: &Tensor,
        previous: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let config = self.config;
        let gradient = gradient.detach();
        let parameter = parameter.detach();
        #[cfg(feature = "nvidia-cuda")]
        if parameter.device().is_cuda() {
            let (weight, momentum) = parameter.cuda_sgd_update(
                &gradient,
                previous,
                rivet_core::cuda_backend::CudaSgdOptions {
                    lr: self.lr,
                    momentum: config.momentum,
                    dampening: config.dampening,
                    weight_decay: config.weight_decay,
                    nesterov: config.nesterov,
                },
            )?;
            return Ok((weight.require_grad()?, momentum));
        }
        let gradient = if config.weight_decay == 0.0 {
            gradient
        } else {
            gradient.add(&parameter.affine(config.weight_decay, 0.0)?)?
        };
        let buffer = if config.momentum == 0.0 {
            None
        } else {
            Some(match previous {
                Some(previous) => previous
                    .affine(config.momentum, 0.0)?
                    .add(&gradient.affine(1.0 - config.dampening, 0.0)?)?,
                None => gradient.clone(),
            })
        };

        let direction = match &buffer {
            Some(buffer) if config.nesterov => {
                gradient.add(&buffer.affine(config.momentum, 0.0)?)?
            }
            Some(buffer) => buffer.clone(),
            None => gradient,
        };
        let next = parameter
            .add(&direction.affine(-self.lr, 0.0)?)?
            .require_grad()?;
        Ok((next, buffer))
    }
}

pub(super) fn validate_lr(lr: f64) -> Result<()> {
    if lr.is_finite() && lr >= 0.0 {
        Ok(())
    } else {
        Err(invalid(
            "learning rate",
            "rate must be finite and nonnegative",
        ))
    }
}
