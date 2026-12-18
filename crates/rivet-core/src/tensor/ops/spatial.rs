//! Strided image and signal operations. The CPU kernels receive an NCHW
//! view and write directly in the requested output order.
use crate::tensor::Tensor;

use crate::OpParams;
use crate::{Error, Result};

crate::tensor::ops::define_ops! { Spatial;
    175: MaxPool2d => Tensor::max_pool2d, Kernel, Fixed(1) -> Tensor [options] => spatial_op, Structured;
    176: AdaptiveMaxPool2d => Tensor::adaptive_max_pool2d, Kernel, Fixed(1) -> Tensor [size, layout] => spatial_op, Structured;
    177: Interpolate1d => Tensor::interpolate1d, Kernel, Fixed(1) -> Tensor [size, options] => spatial_op, Structured;
    178: Interpolate2d => Tensor::interpolate2d, Kernel, Fixed(1) -> Tensor [size, options] => spatial_op, Structured;
    179: UpsampleNearest1d => Tensor::upsample_nearest1d, Composite, Fixed(1) -> Tensor [size, layout] => spatial_op, size1;
    180: UpsampleNearest2d => Tensor::upsample_nearest2d, Composite, Fixed(1) -> Tensor [size, layout] => spatial_op, size2;
    181: Fold => Tensor::fold, Kernel, Fixed(1) -> Tensor [dim, output_size, step] => spatial_op, Structured;
    182: Fold2d => Tensor::fold2d, Kernel, Fixed(1) -> Tensor [output_size, kernel_size, options] => spatial_op, Structured;
    193: AvgPool2d => Tensor::avg_pool2d, Kernel, Fixed(1) -> Tensor [options, count_include_pad] => spatial_op, Structured;
    194: AdaptiveAvgPool2d => Tensor::adaptive_avg_pool2d, Kernel, Fixed(1) -> Tensor [size, layout] => spatial_op, Structured;
    195: UpsampleBilinear2d => Tensor::upsample_bilinear2d, Composite, Fixed(1) -> Tensor [size, align_corners, layout] => spatial_op, bilinear;
    196: GridSample2d => Tensor::grid_sample_2d, Kernel, Fixed(2) -> Tensor [options] => spatial_op, Structured;
    197: Conv1d => Tensor::conv1d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured;
    198: Conv2d => Tensor::conv2d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured;
    199: ConvTranspose1d => Tensor::conv_transpose1d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured;
    200: ConvTranspose2d => Tensor::conv_transpose2d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured;
}

mod options;
pub use options::{
    ConvOptions, GridPadding, GridSampleOptions, Pool2dOptions, ResizeMode, ResizeOptions,
    SpatialLayout,
};

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

impl Tensor {
    /// Mean of each pooling window, optionally counting zero padding.
    pub fn avg_pool2d(&self, options: Pool2dOptions, count_include_pad: bool) -> Result<Self> {
        let _scope = defs::AvgPool2d.enter();
        crate::tensor::ops::special::output::<markers::AvgPool2d>(
            &[self],
            &OpParams::AvgPool {
                options,
                count_include_pad,
            },
        )
    }

    /// Maximum of the in-bounds elements in each pooling window.
    pub fn max_pool2d(&self, options: Pool2dOptions) -> Result<Self> {
        let _scope = defs::MaxPool2d.enter();
        crate::tensor::ops::special::output::<markers::MaxPool2d>(
            &[self],
            &OpParams::MaxPool { options },
        )
    }

    pub fn adaptive_avg_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        let _scope = defs::AdaptiveAvgPool2d.enter();
        crate::tensor::ops::special::output::<markers::AdaptiveAvgPool2d>(
            &[self],
            &OpParams::Size2d { size, layout },
        )
    }

    pub fn adaptive_max_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        let _scope = defs::AdaptiveMaxPool2d.enter();
        crate::tensor::ops::special::output::<markers::AdaptiveMaxPool2d>(
            &[self],
            &OpParams::Size2d { size, layout },
        )
    }

    pub fn interpolate1d(&self, size: usize, options: ResizeOptions) -> Result<Self> {
        let _scope = defs::Interpolate1d.enter();
        crate::tensor::ops::special::output::<markers::Interpolate1d>(
            &[self],
            &OpParams::Resize1d { size, options },
        )
    }

    pub fn interpolate2d(&self, size: [usize; 2], options: ResizeOptions) -> Result<Self> {
        let _scope = defs::Interpolate2d.enter();
        crate::tensor::ops::special::output::<markers::Interpolate2d>(
            &[self],
            &OpParams::Resize2d { size, options },
        )
    }

    pub fn upsample_nearest1d(&self, size: usize, layout: SpatialLayout) -> Result<Self> {
        let _scope = defs::UpsampleNearest1d.enter();
        self.interpolate1d(
            size,
            ResizeOptions {
                layout,
                ..Default::default()
            },
        )
    }

    pub fn upsample_nearest2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        let _scope = defs::UpsampleNearest2d.enter();
        self.interpolate2d(
            size,
            ResizeOptions {
                layout,
                ..Default::default()
            },
        )
    }

    pub fn upsample_bilinear2d(
        &self,
        size: [usize; 2],
        align_corners: bool,
        layout: SpatialLayout,
    ) -> Result<Self> {
        let _scope = defs::UpsampleBilinear2d.enter();
        self.interpolate2d(
            size,
            ResizeOptions {
                layout,
                mode: ResizeMode::Linear,
                align_corners,
                antialias: false,
            },
        )
    }

    /// Sample normalized (x,y) locations. The grid shape is `[N,H,W,2]` or
    /// `[H,W,2]` for unbatched images, regardless of the image layout.
    pub fn grid_sample_2d(&self, grid: &Self, options: GridSampleOptions) -> Result<Self> {
        let _scope = defs::GridSample2d.enter();
        crate::tensor::ops::special::output::<markers::GridSample2d>(
            &[self, grid],
            &OpParams::Grid { options },
        )
    }

    /// Cross-correlate signals with [out, in/groups, kernel] weights.
    pub fn conv1d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<1>,
    ) -> Result<Self> {
        let _scope = defs::Conv1d.enter();
        if let Some(bias) = bias {
            crate::tensor::ops::special::output::<markers::Conv1d>(
                &[self, weight, bias],
                &OpParams::Conv1d { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::Conv1d>(
                &[self, weight],
                &OpParams::Conv1d { options },
            )
        }
    }

    /// Cross-correlate images with [out, in/groups, height, width] weights.
    pub fn conv2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        let _scope = defs::Conv2d.enter();
        if let Some(bias) = bias {
            crate::tensor::ops::special::output::<markers::Conv2d>(
                &[self, weight, bias],
                &OpParams::Conv2d { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::Conv2d>(
                &[self, weight],
                &OpParams::Conv2d { options },
            )
        }
    }

    /// Map signals with [in, out/groups, kernel] weights.
    pub fn conv_transpose1d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<1>,
    ) -> Result<Self> {
        let _scope = defs::ConvTranspose1d.enter();
        if let Some(bias) = bias {
            crate::tensor::ops::special::output::<markers::ConvTranspose1d>(
                &[self, weight, bias],
                &OpParams::Conv1d { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::ConvTranspose1d>(
                &[self, weight],
                &OpParams::Conv1d { options },
            )
        }
    }

    /// Map images with [in, out/groups, height, width] weights.
    pub fn conv_transpose2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        let _scope = defs::ConvTranspose2d.enter();
        if let Some(bias) = bias {
            crate::tensor::ops::special::output::<markers::ConvTranspose2d>(
                &[self, weight, bias],
                &OpParams::Conv2d { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::ConvTranspose2d>(
                &[self, weight],
                &OpParams::Conv2d { options },
            )
        }
    }

    /// Sum windows produced by unfold, leaving uncovered elements zero.
    pub fn fold(&self, dim: usize, output_size: usize, step: usize) -> Result<Self> {
        let _scope = defs::Fold.enter();
        if dim >= self.rank().saturating_sub(1) {
            return Err(Error::InvalidDim {
                dim,
                rank: self.rank().saturating_sub(1),
            });
        }
        crate::tensor::ops::special::output::<markers::Fold>(
            &[self],
            &OpParams::Fold {
                dim: dim as isize,
                output_size,
                step,
            },
        )
    }

    /// Sum image patches in [N, C*KH*KW, L] or [C*KH*KW, L] column order.
    /// Options select output layout, window stride, symmetric padding and dilation.
    pub fn fold2d(
        &self,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        options: ConvOptions<2>,
    ) -> Result<Self> {
        let _scope = defs::Fold2d.enter();
        crate::tensor::ops::special::output::<markers::Fold2d>(
            &[self],
            &OpParams::Fold2d {
                output_size,
                kernel_size,
                options,
            },
        )
    }
}

pub(crate) fn forward_len(
    input: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Result<usize> {
    if kernel == 0 || stride == 0 || dilation == 0 {
        return Err(invalid(
            "window",
            "kernel, stride and dilation must be positive",
        ));
    }
    let padded = padding
        .checked_mul(2)
        .and_then(|p| input.checked_add(p))
        .ok_or(Error::ShapeElementCountOverflow)?;
    let span = (kernel - 1)
        .checked_mul(dilation)
        .and_then(|s| s.checked_add(1))
        .ok_or(Error::ShapeElementCountOverflow)?;
    if span > padded {
        return Err(invalid("window", "kernel exceeds the padded input"));
    }
    Ok((padded - span) / stride + 1)
}

pub(crate) fn window_len(
    input: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    transpose: bool,
    extra: usize,
) -> Result<usize> {
    if !transpose {
        if extra != 0 {
            return Err(invalid(
                "conv",
                "output_padding requires a transposed convolution",
            ));
        }
        return forward_len(input, kernel, stride, padding, dilation);
    }
    if kernel == 0 || stride == 0 || dilation == 0 || extra >= stride.max(dilation) {
        return Err(invalid(
            "conv_transpose",
            "invalid kernel, stride, dilation or output padding",
        ));
    }
    let span = (kernel - 1)
        .checked_mul(dilation)
        .ok_or(Error::ShapeElementCountOverflow)?;
    let padded = (input - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(span))
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_add(extra))
        .ok_or(Error::ShapeElementCountOverflow)?;
    padded
        .checked_sub(
            padding
                .checked_mul(2)
                .ok_or(Error::ShapeElementCountOverflow)?,
        )
        .filter(|&n| n > 0)
        .ok_or(invalid("conv_transpose", "padding leaves no output"))
}
