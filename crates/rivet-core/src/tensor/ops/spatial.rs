//! Strided image and signal operations. The CPU kernels receive an NCHW
//! view and write directly in the requested output order.
use crate::tensor::Tensor;
use crate::tensor::storage::spatial;
use crate::{Error, Result};
use crate::{OpId, OpParams};

crate::tensor::ops::define_ops! { Spatial;
    MaxPool2d => Tensor::max_pool2d, Kernel, Fixed(1) -> Tensor [options] => spatial_op, Structured;
    AdaptiveMaxPool2d => Tensor::adaptive_max_pool2d, Kernel, Fixed(1) -> Tensor [size, layout] => spatial_op, Structured;
    Interpolate1d => Tensor::interpolate1d, Kernel, Fixed(1) -> Tensor [size, options] => spatial_op, Structured;
    Interpolate2d => Tensor::interpolate2d, Kernel, Fixed(1) -> Tensor [size, options] => spatial_op, Structured;
    UpsampleNearest1d => Tensor::upsample_nearest1d, Composite, Fixed(1) -> Tensor [size, layout] => spatial_op, size1;
    UpsampleNearest2d => Tensor::upsample_nearest2d, Composite, Fixed(1) -> Tensor [size, layout] => spatial_op, size2;
    Fold => Tensor::fold, Kernel, Fixed(1) -> Tensor [dim, output_size, step] => spatial_op, Structured;
    Fold2d => Tensor::fold2d, Kernel, Fixed(1) -> Tensor [output_size, kernel_size, options] => spatial_op, Structured;
    AvgPool2d => Tensor::avg_pool2d, Kernel, Fixed(1) -> Tensor [options, count_include_pad] => spatial_op, Structured;
    AdaptiveAvgPool2d => Tensor::adaptive_avg_pool2d, Kernel, Fixed(1) -> Tensor [size, layout] => spatial_op, Structured;
    UpsampleBilinear2d => Tensor::upsample_bilinear2d, Composite, Fixed(1) -> Tensor [size, align_corners, layout] => spatial_op, bilinear;
    GridSample2d => Tensor::grid_sample_2d, Kernel, Fixed(2) -> Tensor [options] => spatial_op, Structured;
    Conv1d => Tensor::conv1d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured;
    Conv2d => Tensor::conv2d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured;
    ConvTranspose1d => Tensor::conv_transpose1d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured;
    ConvTranspose2d => Tensor::conv_transpose2d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured;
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
    // Validate the input before calling a kernel. Normalize only metadata.
    fn image_op(
        &self,
        op: &'static str,
        layout: SpatialLayout,
        float_only: bool,
        apply: impl FnOnce(&Self) -> Result<Self>,
    ) -> Result<Self> {
        if float_only && !self.dtype().is_float() {
            return Err(Error::UnsupportedDTypeForOp {
                op,
                dtype: self.dtype(),
            });
        }
        let batched = match self.rank() {
            3 => self.unsqueeze(0)?,
            4 => self.clone(),
            _ => {
                return Err(invalid(
                    op,
                    "expected a three- or four-dimensional image tensor",
                ));
            }
        };
        let image = match layout {
            SpatialLayout::ChannelsFirst => batched,
            SpatialLayout::ChannelsLast => batched.permute(&[0, 3, 1, 2])?,
        };
        if image.dims()[2..].contains(&0) {
            return Err(invalid(op, "input spatial dimensions must be positive"));
        }
        let output = apply(&image)?;
        if self.rank() == 3 {
            output.squeeze(0)
        } else {
            Ok(output)
        }
    }

    fn signal_as_image(&self, layout: SpatialLayout) -> Result<(Self, usize)> {
        if !matches!(self.rank(), 2 | 3) {
            return Err(invalid(
                "signal",
                "expected a two- or three-dimensional signal tensor",
            ));
        }
        let axis = self.rank()
            - if layout == SpatialLayout::ChannelsFirst {
                1
            } else {
                2
            };
        Ok((self.unsqueeze(axis)?, axis))
    }

    fn spatial_peer(&self, rhs: &Self) -> Result<()> {
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        Ok(())
    }

    /// Mean of each pooling window, optionally counting zero padding.
    pub fn avg_pool2d(&self, options: Pool2dOptions, count_include_pad: bool) -> Result<Self> {
        Self::apply_one(
            OpId::AvgPool2d,
            &[self],
            &OpParams::AvgPool {
                options,
                count_include_pad,
            },
        )
    }

    pub(crate) fn run_avg_pool2d(
        &self,
        options: Pool2dOptions,
        count_include_pad: bool,
    ) -> Result<Self> {
        self.image_op("avg_pool2d", options.layout, true, |x| {
            spatial::pool(x, options, Some(count_include_pad))
        })
    }

    /// Maximum of the in-bounds elements in each pooling window.
    pub fn max_pool2d(&self, options: Pool2dOptions) -> Result<Self> {
        Self::apply_one(OpId::MaxPool2d, &[self], &OpParams::MaxPool { options })
    }

    pub(crate) fn run_max_pool2d(&self, options: Pool2dOptions) -> Result<Self> {
        self.image_op("max_pool2d", options.layout, false, |x| {
            spatial::pool(x, options, None)
        })
    }

    pub fn adaptive_avg_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        Self::apply_one(
            OpId::AdaptiveAvgPool2d,
            &[self],
            &OpParams::Size2d { size, layout },
        )
    }

    pub(crate) fn run_adaptive_avg_pool2d(
        &self,
        size: [usize; 2],
        layout: SpatialLayout,
    ) -> Result<Self> {
        self.image_op("adaptive_avg_pool2d", layout, true, |x| {
            spatial::adaptive(x, size, layout, true)
        })
    }

    pub fn adaptive_max_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        Self::apply_one(
            OpId::AdaptiveMaxPool2d,
            &[self],
            &OpParams::Size2d { size, layout },
        )
    }

    pub(crate) fn run_adaptive_max_pool2d(
        &self,
        size: [usize; 2],
        layout: SpatialLayout,
    ) -> Result<Self> {
        self.image_op("adaptive_max_pool2d", layout, false, |x| {
            spatial::adaptive(x, size, layout, false)
        })
    }

    pub fn interpolate1d(&self, size: usize, options: ResizeOptions) -> Result<Self> {
        Self::apply_one(
            OpId::Interpolate1d,
            &[self],
            &OpParams::Resize1d { size, options },
        )
    }

    pub(crate) fn run_interpolate1d(&self, size: usize, options: ResizeOptions) -> Result<Self> {
        let (x, axis) = self.signal_as_image(options.layout)?;
        x.interpolate2d([1, size], options)?.squeeze(axis)
    }

    pub fn interpolate2d(&self, size: [usize; 2], options: ResizeOptions) -> Result<Self> {
        Self::apply_one(
            OpId::Interpolate2d,
            &[self],
            &OpParams::Resize2d { size, options },
        )
    }

    pub(crate) fn run_interpolate2d(
        &self,
        size: [usize; 2],
        options: ResizeOptions,
    ) -> Result<Self> {
        self.image_op(
            "interpolate2d",
            options.layout,
            options.mode == ResizeMode::Linear,
            |x| spatial::resize(x, size, options),
        )
    }

    pub fn upsample_nearest1d(&self, size: usize, layout: SpatialLayout) -> Result<Self> {
        self.interpolate1d(
            size,
            ResizeOptions {
                layout,
                ..Default::default()
            },
        )
    }

    pub fn upsample_nearest2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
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
        Self::apply_one(
            OpId::GridSample2d,
            &[self, grid],
            &OpParams::Grid { options },
        )
    }

    pub(crate) fn run_grid_sample_2d(
        &self,
        grid: &Self,
        options: GridSampleOptions,
    ) -> Result<Self> {
        self.spatial_peer(grid)?;
        if grid.rank() != self.rank() {
            return Err(invalid(
                "grid_sample_2d",
                "grid rank must match the image rank",
            ));
        }
        let grid = if grid.rank() == 3 {
            grid.unsqueeze(0)?
        } else {
            grid.clone()
        };
        self.image_op("grid_sample_2d", options.layout, true, |x| {
            spatial::grid(x, &grid, options)
        })
    }

    fn convolve(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
        transpose: bool,
    ) -> Result<Self> {
        self.spatial_peer(weight)?;
        if let Some(bias) = bias {
            self.spatial_peer(bias)?;
        }
        self.image_op(
            if transpose {
                "conv_transpose2d"
            } else {
                "conv2d"
            },
            options.layout,
            true,
            |x| spatial::conv(x, weight, bias, options, transpose),
        )
    }

    fn convolve_signal(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<1>,
        transpose: bool,
    ) -> Result<Self> {
        if weight.rank() != 3 {
            return Err(Error::InvalidRank {
                expected: 3,
                actual: weight.rank(),
            });
        }
        let (x, axis) = self.signal_as_image(options.layout)?;
        let opts = ConvOptions {
            stride: [1, options.stride[0]],
            padding: [0, options.padding[0]],
            dilation: [1, options.dilation[0]],
            output_padding: [0, options.output_padding[0]],
            groups: options.groups,
            layout: options.layout,
        };
        x.convolve(&weight.unsqueeze(2)?, bias, opts, transpose)?
            .squeeze(axis)
    }

    /// Cross-correlate signals with [out, in/groups, kernel] weights.
    pub fn conv1d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<1>,
    ) -> Result<Self> {
        if let Some(bias) = bias {
            Self::apply_one(
                OpId::Conv1d,
                &[self, weight, bias],
                &OpParams::Conv1d { options },
            )
        } else {
            Self::apply_one(OpId::Conv1d, &[self, weight], &OpParams::Conv1d { options })
        }
    }

    pub(crate) fn run_conv1d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<1>,
    ) -> Result<Self> {
        self.convolve_signal(weight, bias, options, false)
    }

    /// Cross-correlate images with [out, in/groups, height, width] weights.
    pub fn conv2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        if let Some(bias) = bias {
            Self::apply_one(
                OpId::Conv2d,
                &[self, weight, bias],
                &OpParams::Conv2d { options },
            )
        } else {
            Self::apply_one(OpId::Conv2d, &[self, weight], &OpParams::Conv2d { options })
        }
    }

    pub(crate) fn run_conv2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        self.convolve(weight, bias, options, false)
    }

    /// Map signals with [in, out/groups, kernel] weights.
    pub fn conv_transpose1d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<1>,
    ) -> Result<Self> {
        if let Some(bias) = bias {
            Self::apply_one(
                OpId::ConvTranspose1d,
                &[self, weight, bias],
                &OpParams::Conv1d { options },
            )
        } else {
            Self::apply_one(
                OpId::ConvTranspose1d,
                &[self, weight],
                &OpParams::Conv1d { options },
            )
        }
    }

    pub(crate) fn run_conv_transpose1d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<1>,
    ) -> Result<Self> {
        self.convolve_signal(weight, bias, options, true)
    }

    /// Map images with [in, out/groups, height, width] weights.
    pub fn conv_transpose2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        if let Some(bias) = bias {
            Self::apply_one(
                OpId::ConvTranspose2d,
                &[self, weight, bias],
                &OpParams::Conv2d { options },
            )
        } else {
            Self::apply_one(
                OpId::ConvTranspose2d,
                &[self, weight],
                &OpParams::Conv2d { options },
            )
        }
    }

    pub(crate) fn run_conv_transpose2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        self.convolve(weight, bias, options, true)
    }

    /// Sum windows produced by unfold, leaving uncovered elements zero.
    pub fn fold(&self, dim: usize, output_size: usize, step: usize) -> Result<Self> {
        if dim >= self.rank().saturating_sub(1) {
            return Err(Error::InvalidDim {
                dim,
                rank: self.rank().saturating_sub(1),
            });
        }
        Self::apply_one(
            OpId::Fold,
            &[self],
            &OpParams::Fold {
                dim: dim as isize,
                output_size,
                step,
            },
        )
    }

    pub(crate) fn run_fold(&self, dim: usize, output_size: usize, step: usize) -> Result<Self> {
        let (size, dims) = self.dims().split_last().ok_or(Error::InvalidRank {
            expected: 2,
            actual: self.rank(),
        })?;
        if dim >= dims.len() {
            return Err(Error::InvalidDim {
                dim,
                rank: dims.len(),
            });
        }
        let mut shape = dims.to_vec();
        shape[dim] = output_size;
        let windows = crate::Layout::contiguous(&shape[..]).unfold(dim, *size, step)?;
        if windows.dims() != self.dims() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.dims().to_vec(),
                rhs: windows.dims().to_vec(),
            });
        }
        spatial::fold(self, &windows, &shape)
    }

    /// Sum image patches in [N, C*KH*KW, L] or [C*KH*KW, L] column order.
    /// Options select output layout, window stride, symmetric padding and dilation.
    pub fn fold2d(
        &self,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        options: ConvOptions<2>,
    ) -> Result<Self> {
        Self::apply_one(
            OpId::Fold2d,
            &[self],
            &OpParams::Fold2d {
                output_size,
                kernel_size,
                options,
            },
        )
    }

    pub(crate) fn run_fold2d(
        &self,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        options: ConvOptions<2>,
    ) -> Result<Self> {
        let x = match self.rank() {
            2 => self.unsqueeze(0)?,
            3 => self.clone(),
            _ => return Err(invalid("fold2d", "expected rank two or three columns")),
        };
        let y = spatial::fold_image(&x, output_size, kernel_size, options)?;
        if self.rank() == 2 {
            y.squeeze(0)
        } else {
            Ok(y)
        }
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
