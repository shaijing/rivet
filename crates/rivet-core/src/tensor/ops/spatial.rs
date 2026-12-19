//! Strided image and signal operations. The host kernels receive an NCHW
//! view and write directly in the requested output order.
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{bind, primitives};

use crate::OpParams;
use crate::{Error, Result};

crate::tensor::ops::define_ops! { Spatial;
    175: MaxPool2d => Tensor::max_pool2d, Kernel, Fixed(1) -> Tensor [options] => spatial_op, Structured jvp(Custom) jet(Recurrence) ir(MaxPool "rivet.max_pool2d") lowering(StableHlo, cpu);
    176: AdaptiveMaxPool2d => Tensor::adaptive_max_pool2d, Kernel, Fixed(1) -> Tensor [size, layout] => spatial_op, Structured jvp(Custom) jet(Recurrence) ir(Size2d "rivet.adaptive_max_pool2d") lowering(Decomposition shared(all) => image);
    177: Interpolate1d => Tensor::interpolate1d, Kernel, Fixed(1) -> Tensor [size, options] => spatial_op, Structured jvp(Linear) ir(Resize1d "rivet.interpolate1d") lowering(Decomposition shared(all) => image);
    178: Interpolate2d => Tensor::interpolate2d, Kernel, Fixed(1) -> Tensor [size, options] => spatial_op, Structured jvp(Linear) ir(Resize2d "rivet.interpolate2d") lowering(Decomposition shared(all) => image);
    179: UpsampleNearest1d => Tensor::upsample_nearest1d, Composite, Fixed(1) -> Tensor [size, layout] => spatial_op, NoKernel jvp(Composite) ir(Size1d "rivet.upsample_nearest1d") lowering(Decomposition shared(all) => image);
    180: UpsampleNearest2d => Tensor::upsample_nearest2d, Composite, Fixed(1) -> Tensor [size, layout] => spatial_op, NoKernel jvp(Composite) ir(Size2d "rivet.upsample_nearest2d") lowering(Decomposition shared(all) => image);
    181: Fold => Tensor::fold, Kernel, Fixed(1) -> Tensor [dim, output_size, step] => spatial_op, Structured jvp(Linear) ir(Fold "rivet.fold") lowering(Decomposition shared(all) => image);
    182: Fold2d => Tensor::fold2d, Kernel, Fixed(1) -> Tensor [output_size, kernel_size, options] => spatial_op, Structured jvp(Linear) ir(Fold2d "rivet.fold2d") lowering(Decomposition shared(all) => image);
    193: AvgPool2d => Tensor::avg_pool2d, Kernel, Fixed(1) -> Tensor [options, count_include_pad] => spatial_op, Structured jvp(Linear) ir(AvgPool "rivet.avg_pool2d") lowering(Decomposition, cpu);
    194: AdaptiveAvgPool2d => Tensor::adaptive_avg_pool2d, Kernel, Fixed(1) -> Tensor [size, layout] => spatial_op, Structured jvp(Linear) ir(Size2d "rivet.adaptive_avg_pool2d") lowering(Decomposition shared(float) => image);
    195: UpsampleBilinear2d => Tensor::upsample_bilinear2d, Composite, Fixed(1) -> Tensor [size, align_corners, layout] => spatial_op, NoKernel jvp(Composite) ir(Bilinear "rivet.upsample_bilinear2d") lowering(Decomposition shared(float) => image);
    196: GridSample2d => Tensor::grid_sample_2d, Kernel, Fixed(2) -> Tensor [options] => spatial_op, Structured jvp(Custom) jet(Recurrence) ir(Grid "rivet.grid_sample_2d") lowering(Decomposition shared(float) => image);
    197: Conv1d => Tensor::conv1d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured jvp(Custom) jet(Recurrence) ir(Conv1d "rivet.conv1d") lowering(StableHlo, cpu);
    198: Conv2d => Tensor::conv2d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured jvp(Custom) jet(Recurrence) ir(Conv2d "rivet.conv2d") lowering(StableHlo, cpu);
    199: ConvTranspose1d => Tensor::conv_transpose1d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured jvp(Custom) jet(Recurrence) ir(Conv1d "rivet.conv_transpose1d") lowering(Decomposition, cpu);
    200: ConvTranspose2d => Tensor::conv_transpose2d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured jvp(Custom) jet(Recurrence) ir(Conv2d "rivet.conv_transpose2d") lowering(Decomposition, cpu);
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
        bind(primitives::AvgPool2d, [self], (options, count_include_pad))
    }

    /// Maximum of the in-bounds elements in each pooling window.
    pub fn max_pool2d(&self, options: Pool2dOptions) -> Result<Self> {
        bind(primitives::MaxPool2d, [self], options)
    }

    pub fn adaptive_avg_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        bind(primitives::AdaptiveAvgPool2d, [self], (size, layout))
    }

    pub fn adaptive_max_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        bind(primitives::AdaptiveMaxPool2d, [self], (size, layout))
    }

    pub fn interpolate1d(&self, size: usize, options: ResizeOptions) -> Result<Self> {
        bind(primitives::Interpolate1d, [self], (size, options))
    }

    pub fn interpolate2d(&self, size: [usize; 2], options: ResizeOptions) -> Result<Self> {
        bind(primitives::Interpolate2d, [self], (size, options))
    }

    pub fn upsample_nearest1d(&self, size: usize, layout: SpatialLayout) -> Result<Self> {
        bind(primitives::UpsampleNearest1d, [self], (size, layout))
    }

    pub fn upsample_nearest2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        bind(primitives::UpsampleNearest2d, [self], (size, layout))
    }

    pub fn upsample_bilinear2d(
        &self,
        size: [usize; 2],
        align_corners: bool,
        layout: SpatialLayout,
    ) -> Result<Self> {
        bind(
            primitives::UpsampleBilinear2d,
            [self],
            (size, align_corners, layout),
        )
    }

    /// Sample normalized (x,y) locations. The grid shape is `[N,H,W,2]` or
    /// `[H,W,2]` for unbatched images, regardless of the image layout.
    pub fn grid_sample_2d(&self, grid: &Self, options: GridSampleOptions) -> Result<Self> {
        bind(primitives::GridSample2d, [self, grid], options)
    }

    /// Cross-correlate signals with [out, in/groups, kernel] weights.
    pub fn conv1d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<1>,
    ) -> Result<Self> {
        bind(primitives::Conv1d, (self, weight, bias), options)
    }

    /// Cross-correlate images with [out, in/groups, height, width] weights.
    pub fn conv2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        bind(primitives::Conv2d, (self, weight, bias), options)
    }

    /// Map signals with [in, out/groups, kernel] weights.
    pub fn conv_transpose1d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<1>,
    ) -> Result<Self> {
        bind(primitives::ConvTranspose1d, (self, weight, bias), options)
    }

    /// Map images with [in, out/groups, height, width] weights.
    pub fn conv_transpose2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        bind(primitives::ConvTranspose2d, (self, weight, bias), options)
    }

    /// Sum windows produced by unfold, leaving uncovered elements zero.
    pub fn fold(&self, dim: usize, output_size: usize, step: usize) -> Result<Self> {
        bind(primitives::Fold, [self], (dim, output_size, step))
    }

    /// Sum image patches in [N, C*KH*KW, L] or [C*KH*KW, L] column order.
    /// Options select output layout, window stride, symmetric padding and dilation.
    pub fn fold2d(
        &self,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        options: ConvOptions<2>,
    ) -> Result<Self> {
        bind(
            primitives::Fold2d,
            [self],
            (output_size, kernel_size, options),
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

impl Eager<[&Tensor; 1], (Pool2dOptions, bool)> for primitives::AvgPool2d {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (options, count_include_pad): (Pool2dOptions, bool),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::AvgPool2d>(
            &[this],
            &OpParams::AvgPool {
                options,
                count_include_pad,
            },
        )
    }
}

impl Eager<[&Tensor; 1], Pool2dOptions> for primitives::MaxPool2d {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], options: Pool2dOptions) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::MaxPool2d>(
            &[this],
            &OpParams::MaxPool { options },
        )
    }
}

impl Eager<[&Tensor; 1], ([usize; 2], SpatialLayout)> for primitives::AdaptiveAvgPool2d {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (size, layout): ([usize; 2], SpatialLayout),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::AdaptiveAvgPool2d>(
            &[this],
            &OpParams::Size2d { size, layout },
        )
    }
}

impl Eager<[&Tensor; 1], ([usize; 2], SpatialLayout)> for primitives::AdaptiveMaxPool2d {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (size, layout): ([usize; 2], SpatialLayout),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::AdaptiveMaxPool2d>(
            &[this],
            &OpParams::Size2d { size, layout },
        )
    }
}

impl Eager<[&Tensor; 1], (usize, ResizeOptions)> for primitives::Interpolate1d {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (size, options): (usize, ResizeOptions),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Interpolate1d>(
            &[this],
            &OpParams::Resize1d { size, options },
        )
    }
}

impl Eager<[&Tensor; 1], ([usize; 2], ResizeOptions)> for primitives::Interpolate2d {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (size, options): ([usize; 2], ResizeOptions),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Interpolate2d>(
            &[this],
            &OpParams::Resize2d { size, options },
        )
    }
}

impl Eager<[&Tensor; 1], (usize, SpatialLayout)> for primitives::UpsampleNearest1d {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (size, layout): (usize, SpatialLayout),
    ) -> Result<Self::Output> {
        this.interpolate1d(
            size,
            ResizeOptions {
                layout,
                ..Default::default()
            },
        )
    }
}

impl Eager<[&Tensor; 1], ([usize; 2], SpatialLayout)> for primitives::UpsampleNearest2d {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (size, layout): ([usize; 2], SpatialLayout),
    ) -> Result<Self::Output> {
        this.interpolate2d(
            size,
            ResizeOptions {
                layout,
                ..Default::default()
            },
        )
    }
}

impl Eager<[&Tensor; 1], ([usize; 2], bool, SpatialLayout)> for primitives::UpsampleBilinear2d {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (size, align_corners, layout): ([usize; 2], bool, SpatialLayout),
    ) -> Result<Self::Output> {
        this.interpolate2d(
            size,
            ResizeOptions {
                layout,
                mode: ResizeMode::Linear,
                align_corners,
                antialias: false,
            },
        )
    }
}

impl Eager<[&Tensor; 2], GridSampleOptions> for primitives::GridSample2d {
    type Output = Tensor;

    fn eager(self, [this, grid]: [&Tensor; 2], options: GridSampleOptions) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::GridSample2d>(
            &[this, grid],
            &OpParams::Grid { options },
        )
    }
}

impl Eager<(&Tensor, &Tensor, Option<&Tensor>), ConvOptions<1>> for primitives::Conv1d {
    type Output = Tensor;

    fn eager(
        self,
        (this, weight, bias): (&Tensor, &Tensor, Option<&Tensor>),
        options: ConvOptions<1>,
    ) -> Result<Self::Output> {
        if let Some(bias) = bias {
            crate::tensor::ops::special::output::<markers::Conv1d>(
                &[this, weight, bias],
                &OpParams::Conv1d { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::Conv1d>(
                &[this, weight],
                &OpParams::Conv1d { options },
            )
        }
    }
}

impl Eager<(&Tensor, &Tensor, Option<&Tensor>), ConvOptions<2>> for primitives::Conv2d {
    type Output = Tensor;

    fn eager(
        self,
        (this, weight, bias): (&Tensor, &Tensor, Option<&Tensor>),
        options: ConvOptions<2>,
    ) -> Result<Self::Output> {
        if let Some(bias) = bias {
            crate::tensor::ops::special::output::<markers::Conv2d>(
                &[this, weight, bias],
                &OpParams::Conv2d { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::Conv2d>(
                &[this, weight],
                &OpParams::Conv2d { options },
            )
        }
    }
}

impl Eager<(&Tensor, &Tensor, Option<&Tensor>), ConvOptions<1>> for primitives::ConvTranspose1d {
    type Output = Tensor;

    fn eager(
        self,
        (this, weight, bias): (&Tensor, &Tensor, Option<&Tensor>),
        options: ConvOptions<1>,
    ) -> Result<Self::Output> {
        if let Some(bias) = bias {
            crate::tensor::ops::special::output::<markers::ConvTranspose1d>(
                &[this, weight, bias],
                &OpParams::Conv1d { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::ConvTranspose1d>(
                &[this, weight],
                &OpParams::Conv1d { options },
            )
        }
    }
}

impl Eager<(&Tensor, &Tensor, Option<&Tensor>), ConvOptions<2>> for primitives::ConvTranspose2d {
    type Output = Tensor;

    fn eager(
        self,
        (this, weight, bias): (&Tensor, &Tensor, Option<&Tensor>),
        options: ConvOptions<2>,
    ) -> Result<Self::Output> {
        if let Some(bias) = bias {
            crate::tensor::ops::special::output::<markers::ConvTranspose2d>(
                &[this, weight, bias],
                &OpParams::Conv2d { options },
            )
        } else {
            crate::tensor::ops::special::output::<markers::ConvTranspose2d>(
                &[this, weight],
                &OpParams::Conv2d { options },
            )
        }
    }
}

impl Eager<[&Tensor; 1], (usize, usize, usize)> for primitives::Fold {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (dim, output_size, step): (usize, usize, usize),
    ) -> Result<Self::Output> {
        if dim >= this.rank().saturating_sub(1) {
            return Err(Error::InvalidDim {
                dim,
                rank: this.rank().saturating_sub(1),
            });
        }
        crate::tensor::ops::special::output::<markers::Fold>(
            &[this],
            &OpParams::Fold {
                dim: dim as isize,
                output_size,
                step,
            },
        )
    }
}

impl Eager<[&Tensor; 1], ([usize; 2], [usize; 2], ConvOptions<2>)> for primitives::Fold2d {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (output_size, kernel_size, options): ([usize; 2], [usize; 2], ConvOptions<2>),
    ) -> Result<Self::Output> {
        crate::tensor::ops::special::output::<markers::Fold2d>(
            &[this],
            &OpParams::Fold2d {
                output_size,
                kernel_size,
                options,
            },
        )
    }
}
