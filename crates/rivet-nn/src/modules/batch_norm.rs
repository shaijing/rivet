use std::sync::{Mutex, MutexGuard, PoisonError};

use rivet_core::{DType, Device, RandomKey, Result, Tensor};

use crate::{ModuleT, SpatialLayout, StateDict, StatefulModule, invalid};

/// Batch normalization for batched 2D feature maps, with running statistics.
#[derive(Debug)]
pub struct BatchNorm2d {
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    channels: usize,
    eps: f64,
    momentum: f64,
    layout: SpatialLayout,
    training: bool,
    running: Mutex<RunningStats>,
}

#[derive(Debug, Clone)]
struct RunningStats {
    mean: Tensor,
    variance: Tensor,
}

impl Clone for BatchNorm2d {
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            bias: self.bias.clone(),
            channels: self.channels,
            eps: self.eps,
            momentum: self.momentum,
            layout: self.layout,
            training: self.training,
            running: Mutex::new(self.running().clone()),
        }
    }
}

impl BatchNorm2d {
    /// Create a layer with zero running mean and unit running variance.
    /// Momentum is the weight given to the current batch when updating statistics.
    pub fn new(
        channels: usize,
        eps: f64,
        momentum: f64,
        affine: bool,
        layout: SpatialLayout,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if channels == 0 || !eps.is_finite() || eps < 0.0 || !(0.0..=1.0).contains(&momentum) {
            return Err(invalid(
                "BatchNorm2d",
                "invalid channels, epsilon, or momentum",
            ));
        }
        if !matches!(dtype, DType::F32 | DType::F64) {
            return Err(invalid("BatchNorm2d", "dtype must be float32 or float64"));
        }
        let mean = Tensor::zeros([channels], dtype, device)?;
        let variance = Tensor::ones([channels], dtype, device)?;
        Ok(Self {
            weight: affine.then(|| variance.require_grad()).transpose()?,
            bias: affine.then(|| mean.require_grad()).transpose()?,
            channels,
            eps,
            momentum,
            layout,
            training: true,
            running: Mutex::new(RunningStats { mean, variance }),
        })
    }

    fn running(&self) -> MutexGuard<'_, RunningStats> {
        self.running.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_with_mode(input, self.training)
    }

    pub fn forward_with_mode(&self, input: &Tensor, training: bool) -> Result<Tensor> {
        let (channel_axis, reduce_axes, broadcast_shape) = match self.layout {
            SpatialLayout::ChannelsFirst => (1, [0, 2, 3], [1, self.channels, 1, 1]),
            SpatialLayout::ChannelsLast => (3, [0, 1, 2], [1, 1, 1, self.channels]),
        };
        if input.rank() != 4 || input.dims()[channel_axis] != self.channels {
            return Err(invalid(
                "BatchNorm2d",
                "expected a rank-four input with the configured channel count",
            ));
        }
        {
            let running = self.running();
            if running.mean.dtype() != input.dtype()
                || !running.mean.device().same_device(input.device())
            {
                return Err(invalid(
                    "BatchNorm2d",
                    "input dtype and device must match the layer",
                ));
            }
        }
        let count = input.elem_count() / self.channels;
        let (variance, mean) = if training {
            if count < 2 {
                return Err(invalid(
                    "BatchNorm2d",
                    "training requires at least two values per channel",
                ));
            }
            input.var_mean_dims(&reduce_axes, false, 0)?
        } else {
            let running = self.running();
            (running.variance.clone(), running.mean.clone())
        };

        let scale = variance
            .affine(1.0, self.eps)?
            .rsqrt()?
            .reshape(broadcast_shape)?;
        let mut output = input
            .broadcast_sub(&mean.reshape(broadcast_shape)?)?
            .broadcast_mul(&scale)?;
        if let Some(weight) = &self.weight {
            output = output.broadcast_mul(&weight.reshape(broadcast_shape)?)?;
        }
        if let Some(bias) = &self.bias {
            output = output.broadcast_add(&bias.reshape(broadcast_shape)?)?;
        }
        if training && self.momentum != 0.0 {
            let mut running = self.running();
            let retain = 1.0 - self.momentum;
            // Training normalization uses population variance; the moving estimate
            // uses sample variance, as in PyTorch.
            let correction = count as f64 / (count - 1) as f64;
            let mean = running
                .mean
                .affine(retain, 0.0)?
                .add(&mean.detach().affine(self.momentum, 0.0)?)?;
            let variance = running
                .variance
                .affine(retain, 0.0)?
                .add(&variance.detach().affine(self.momentum * correction, 0.0)?)?;
            *running = RunningStats { mean, variance };
        }
        Ok(output)
    }
}

impl ModuleT for BatchNorm2d {
    fn forward_t(&self, input: &Tensor, training: bool, _: RandomKey) -> Result<Tensor> {
        self.forward_with_mode(input, training)
    }
}

impl StatefulModule for BatchNorm2d {
    fn training(&self) -> bool {
        self.training
    }

    fn train(&mut self, training: bool) {
        self.training = training;
    }

    fn named_parameters(&self) -> StateDict {
        [("weight", &self.weight), ("bias", &self.bias)]
            .into_iter()
            .filter_map(|(name, tensor)| Some((name.into(), tensor.as_ref()?.clone())))
            .collect()
    }

    fn named_buffers(&self) -> StateDict {
        let running = self.running();
        StateDict::from([
            ("running_mean".into(), running.mean.clone()),
            ("running_var".into(), running.variance.clone()),
        ])
    }

    fn apply_state(&mut self, mut state: StateDict) {
        if let Some(weight) = state.remove("weight") {
            self.weight = Some(weight);
        }
        if let Some(bias) = state.remove("bias") {
            self.bias = Some(bias);
        }
        let mut running = self.running();
        if let Some(mean) = state.remove("running_mean") {
            running.mean = mean;
        }
        if let Some(variance) = state.remove("running_var") {
            running.variance = variance;
        }
    }
}
