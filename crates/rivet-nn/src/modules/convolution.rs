use rivet_core::{ConvOptions, DType, Device, RandomKey, Result, Tensor};

use crate::state::layer_state;
use crate::{Module, invalid};

/// A grouped convolution with trainable weights and optional bias.
#[derive(Debug, Clone)]
pub struct Conv<const D: usize, const TRANSPOSED: bool> {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub(crate) training: bool,
    options: ConvOptions<D>,
}

pub type Conv1d = Conv<1, false>;
pub type Conv2d = Conv<2, false>;
pub type Conv3d = Conv<3, false>;
pub type ConvTranspose1d = Conv<1, true>;
pub type ConvTranspose2d = Conv<2, true>;
pub type ConvTranspose3d = Conv<3, true>;

impl<const D: usize, const TRANSPOSED: bool> Conv<D, TRANSPOSED>
where
    Self: Module,
{
    /// Initialize weights and bias uniformly with the bound used by PyTorch.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; D],
        options: ConvOptions<D>,
        bias: bool,
        dtype: DType,
        device: &Device,
        key: RandomKey,
    ) -> Result<Self> {
        let groups = options.groups;
        if groups == 0
            || in_channels == 0
            || out_channels == 0
            || !in_channels.is_multiple_of(groups)
            || !out_channels.is_multiple_of(groups)
        {
            return Err(invalid(
                "Conv",
                "channel counts must be positive multiples of groups",
            ));
        }
        if kernel_size.contains(&0) || options.stride.contains(&0) || options.dilation.contains(&0)
        {
            return Err(invalid(
                "Conv",
                "kernel size, stride, and dilation must be positive",
            ));
        }
        for axis in 0..D {
            let output_padding = options.output_padding[axis];
            if (!TRANSPOSED && output_padding != 0)
                || (TRANSPOSED
                    && output_padding >= options.stride[axis].max(options.dilation[axis]))
            {
                return Err(invalid("Conv", "invalid output padding"));
            }
        }
        let (outer, inner) = if TRANSPOSED {
            (in_channels, out_channels / groups)
        } else {
            (out_channels, in_channels / groups)
        };
        let fan_in = kernel_size
            .iter()
            .try_fold(inner, |n, k| n.checked_mul(*k))
            .ok_or(rivet_core::Error::ShapeElementCountOverflow)?;
        let bound = 1.0 / (fan_in as f64).sqrt();
        let mut shape = vec![outer, inner];
        shape.extend(kernel_size);
        let initialize = |shape: &[usize], stream| {
            key.fold_in(stream)
                .uniform(shape, dtype, device)?
                .affine(2.0 * bound, -bound)?
                .require_grad()
        };
        Ok(Self {
            weight: initialize(&shape, 0)?,
            bias: bias.then(|| initialize(&[out_channels], 1)).transpose()?,
            training: true,
            options,
        })
    }
}

macro_rules! conv_forward {
    ($layer:ty, $op:ident) => {
        impl Module for $layer {
            fn forward(&self, input: &Tensor) -> Result<Tensor> {
                input.$op(&self.weight, self.bias.as_ref(), self.options)
            }
        }
    };
}

conv_forward!(Conv1d, conv1d);
conv_forward!(Conv2d, conv2d);
conv_forward!(ConvTranspose1d, conv_transpose1d);
conv_forward!(ConvTranspose2d, conv_transpose2d);

layer_state!(Conv1d, [weight], [bias]);
layer_state!(Conv2d, [weight], [bias]);
layer_state!(ConvTranspose1d, [weight], [bias]);
layer_state!(ConvTranspose2d, [weight], [bias]);

impl<const TRANSPOSED: bool> Module for Conv<3, TRANSPOSED> {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        super::volume_convolution::convolve(
            input,
            &self.weight,
            self.bias.as_ref(),
            self.options,
            TRANSPOSED,
        )
    }
}

layer_state!(Conv3d, [weight], [bias]);
layer_state!(ConvTranspose3d, [weight], [bias]);
