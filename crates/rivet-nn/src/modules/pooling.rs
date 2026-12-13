use rivet_core::{Pool2dOptions, Result, SpatialLayout, Tensor};

use crate::state::layer_state;
use crate::{Module, invalid};

fn validate_fixed(options: Pool2dOptions) -> Result<()> {
    if options.kernel_size.contains(&0) || options.stride.contains(&0) {
        return Err(invalid("pool2d", "kernel size and stride must be positive"));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub struct MaxPool2d {
    options: Pool2dOptions,
    pub(crate) training: bool,
}

impl MaxPool2d {
    pub fn new(options: Pool2dOptions) -> Result<Self> {
        validate_fixed(options)?;
        Ok(Self {
            options,
            training: true,
        })
    }
}

impl Module for MaxPool2d {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.max_pool2d(self.options)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AvgPool2d {
    options: Pool2dOptions,
    count_include_pad: bool,
    pub(crate) training: bool,
}

impl AvgPool2d {
    pub fn new(options: Pool2dOptions, count_include_pad: bool) -> Result<Self> {
        validate_fixed(options)?;
        Ok(Self {
            options,
            count_include_pad,
            training: true,
        })
    }
}

impl Module for AvgPool2d {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.avg_pool2d(self.options, self.count_include_pad)
    }
}

macro_rules! adaptive_pool {
    ($layer:ident, $op:ident) => {
        #[derive(Debug, Clone, Copy)]
        pub struct $layer {
            output_size: [usize; 2],
            layout: SpatialLayout,
            pub(crate) training: bool,
        }

        impl $layer {
            pub fn new(output_size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
                if output_size.contains(&0) {
                    return Err(invalid("adaptive_pool2d", "output size must be positive"));
                }
                Ok(Self {
                    output_size,
                    layout,
                    training: true,
                })
            }
        }

        impl Module for $layer {
            fn forward(&self, input: &Tensor) -> Result<Tensor> {
                input.$op(self.output_size, self.layout)
            }
        }
    };
}

adaptive_pool!(AdaptiveAvgPool2d, adaptive_avg_pool2d);
adaptive_pool!(AdaptiveMaxPool2d, adaptive_max_pool2d);

layer_state!(MaxPool2d, [], []);
layer_state!(AvgPool2d, [], []);
layer_state!(AdaptiveMaxPool2d, [], []);
layer_state!(AdaptiveAvgPool2d, [], []);
