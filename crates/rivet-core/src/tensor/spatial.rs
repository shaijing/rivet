//! Strided image and signal operations. The CPU kernels receive an NCHW
//! view and write directly in the requested output order.
use super::Tensor;
#[cfg(feature = "autograd")]
use crate::autograd::precision;
#[cfg(feature = "autograd")]
use crate::autograd::{SpatialRule, VjpRule};
use crate::cpu_backend::spatial as cpu;
use crate::{DType, Error, Result};

/// Layout of input and output samples. The batch dimension is optional.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SpatialLayout {
    #[default]
    ChannelsFirst,
    ChannelsLast,
}

/// Fixed pooling windows. Padding is symmetric on each axis.
#[derive(Clone, Copy, Debug)]
pub struct Pool2dOptions {
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub layout: SpatialLayout,
}

impl Pool2dOptions {
    /// Use non-overlapping windows and zero padding.
    pub fn new(kernel_size: [usize; 2]) -> Self {
        Self {
            kernel_size,
            stride: kernel_size,
            padding: [0; 2],
            layout: SpatialLayout::default(),
        }
    }
}

/// Nearest selects the lower input index. NearestExact uses pixel centers.
/// Linear uses bilinear interpolation on images.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ResizeMode {
    #[default]
    Nearest,
    NearestExact,
    Linear,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ResizeOptions {
    pub mode: ResizeMode,
    pub align_corners: bool,
    pub antialias: bool,
    pub layout: SpatialLayout,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GridPadding {
    #[default]
    Zeros,
    Border,
    Reflection,
}

#[derive(Clone, Copy, Debug)]
pub struct GridSampleOptions {
    pub mode: ResizeMode,
    pub padding: GridPadding,
    pub align_corners: bool,
    pub layout: SpatialLayout,
}

impl Default for GridSampleOptions {
    fn default() -> Self {
        Self {
            mode: ResizeMode::Linear,
            padding: GridPadding::Zeros,
            align_corners: false,
            layout: SpatialLayout::default(),
        }
    }
}

/// Convolution or image-column folding. `output_padding` extends only
/// the output of transposed convolutions, on the trailing side of each axis.
#[derive(Clone, Copy, Debug)]
pub struct ConvOptions<const D: usize> {
    pub stride: [usize; D],
    pub padding: [usize; D],
    pub dilation: [usize; D],
    pub output_padding: [usize; D],
    pub groups: usize,
    pub layout: SpatialLayout,
}

impl<const D: usize> Default for ConvOptions<D> {
    fn default() -> Self {
        Self {
            stride: [1; D],
            padding: [0; D],
            dilation: [1; D],
            output_padding: [0; D],
            groups: 1,
            layout: SpatialLayout::default(),
        }
    }
}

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

    fn pool_image(&self, options: Pool2dOptions, average: Option<bool>) -> Result<Self> {
        let op = if average.is_some() {
            "avg_pool2d"
        } else {
            "max_pool2d"
        };
        self.image_op(op, options.layout, average.is_some(), |x| {
            if x.device().is_cuda() {
                return super::spatial_cuda::pool(x, options, average);
            }
            let output = cpu::pool(x, options, average)?;
            #[cfg(feature = "autograd")]
            let output = output.record([x], || {
                Ok(VjpRule::Spatial(SpatialRule::pool(
                    x,
                    options.layout,
                    Some(options),
                    average,
                )?))
            })?;
            Ok(output)
        })
    }

    fn adaptive_pool_image(
        &self,
        size: [usize; 2],
        layout: SpatialLayout,
        average: bool,
    ) -> Result<Self> {
        let op = if average {
            "adaptive_avg_pool2d"
        } else {
            "adaptive_max_pool2d"
        };
        self.image_op(op, layout, average, |x| {
            if x.device().is_cuda() {
                return super::spatial_cuda::adaptive(x, size, layout, average);
            }
            let output = cpu::adaptive(x, size, layout, average)?;
            #[cfg(feature = "autograd")]
            let output = output.record([x], || {
                Ok(VjpRule::Spatial(SpatialRule::pool(
                    x,
                    layout,
                    None,
                    average.then_some(false),
                )?))
            })?;
            Ok(output)
        })
    }

    /// Mean of each pooling window, optionally counting zero padding.
    pub fn avg_pool2d(&self, options: Pool2dOptions, count_include_pad: bool) -> Result<Self> {
        self.pool_image(options, Some(count_include_pad))
    }

    /// Maximum of the in-bounds elements in each pooling window.
    pub fn max_pool2d(&self, options: Pool2dOptions) -> Result<Self> {
        self.pool_image(options, None)
    }

    pub fn adaptive_avg_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        self.adaptive_pool_image(size, layout, true)
    }

    pub fn adaptive_max_pool2d(&self, size: [usize; 2], layout: SpatialLayout) -> Result<Self> {
        self.adaptive_pool_image(size, layout, false)
    }

    pub fn interpolate1d(&self, size: usize, options: ResizeOptions) -> Result<Self> {
        let (x, axis) = self.signal_as_image(options.layout)?;
        x.interpolate2d([1, size], options)?.squeeze(axis)
    }

    pub fn interpolate2d(&self, size: [usize; 2], options: ResizeOptions) -> Result<Self> {
        self.image_op(
            "interpolate2d",
            options.layout,
            options.mode == ResizeMode::Linear,
            |x| {
                if x.device().is_cuda() {
                    return super::spatial_cuda::resize(x, size, options);
                }
                let result = cpu::resize(x, size, options)?;
                #[cfg(feature = "autograd")]
                let result = result.record([x], || {
                    Ok(VjpRule::Interpolation(
                        crate::autograd::InterpolationRule::Resize {
                            input: [x.dims()[2], x.dims()[3]],
                            options,
                        },
                    ))
                })?;
                Ok(result)
            },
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

    /// Sample normalized (x,y) locations. The grid shape is [N,H,W,2] or
    /// [H,W,2] for unbatched images, regardless of the image layout.
    pub fn grid_sample_2d(&self, grid: &Self, options: GridSampleOptions) -> Result<Self> {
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
            if x.device().is_cuda() {
                return super::spatial_cuda::grid(x, &grid, options);
            }
            let y = cpu::grid(x, &grid, options)?;
            #[cfg(feature = "autograd")]
            let y = y.record([x, &grid], || {
                Ok(VjpRule::Grid(crate::autograd::GridRule::new(
                    x, &grid, options,
                )?))
            })?;
            Ok(y)
        })
    }

    fn convolve(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
        transpose: bool,
    ) -> Result<Self> {
        #[cfg(feature = "autograd")]
        if let Some(policy) = precision::pair(self, weight)
            && bias.is_none_or(precision::eligible)
        {
            let _guard = crate::autograd::AutocastGuard::new(None);
            let bias = bias.map(precision::full).transpose()?;
            return policy.rounded(self)?.convolve_impl(
                &policy.rounded(weight)?,
                bias.as_ref(),
                options,
                transpose,
                Some(policy.compute_dtype()),
            );
        }
        self.convolve_impl(weight, bias, options, transpose, None)
    }

    fn convolve_impl(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
        transpose: bool,
        _compute: Option<DType>,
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
            |x| {
                let output = if x.device().is_cuda() {
                    #[cfg(feature = "nvidia-cuda")]
                    if let Some(output) = super::spatial_cuda::try_native_conv(
                        x, weight, bias, options, transpose, _compute,
                    )? {
                        output
                    } else {
                        return super::spatial_cuda::conv(x, weight, bias, options, transpose);
                    }
                    #[cfg(not(feature = "nvidia-cuda"))]
                    unreachable!("CUDA device without CUDA support")
                } else {
                    cpu::conv(x, weight, bias, options, transpose)?
                };
                #[cfg(feature = "autograd")]
                let output = output.record_optional([Some(x), Some(weight), bias], || {
                    Ok(VjpRule::Spatial(SpatialRule::conv(
                        x, weight, options, transpose,
                    )?))
                })?;
                Ok(output)
            },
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
        self.convolve_signal(weight, bias, options, false)
    }

    /// Cross-correlate images with [out, in/groups, height, width] weights.
    pub fn conv2d(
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
        self.convolve_signal(weight, bias, options, true)
    }

    /// Map images with [in, out/groups, height, width] weights.
    pub fn conv_transpose2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: ConvOptions<2>,
    ) -> Result<Self> {
        self.convolve(weight, bias, options, true)
    }

    pub(crate) fn fold_layout(&self, positions: &crate::Layout, dims: &[usize]) -> Result<Self> {
        #[cfg(feature = "nvidia-cuda")]
        if let crate::Storage::Cuda(data) = self.storage() {
            let shape = crate::Shape::from(dims);
            let values = data.fold(self.layout(), positions, shape.checked_elem_count()?)?;
            return Self::from_exact_owned_storage(crate::Storage::Cuda(values), shape);
        }
        cpu::fold(self, positions, dims)
    }

    /// Sum windows produced by unfold, leaving uncovered elements zero.
    pub fn fold(&self, dim: usize, output_size: usize, step: usize) -> Result<Self> {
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
        let value = self.fold_layout(&windows, &shape)?;
        #[cfg(feature = "autograd")]
        let value = value.record_index(self, || {
            if self.elem_count() == 0 {
                return Ok(crate::autograd::IndexRule::Empty(self.shape().clone()));
            }
            Ok(crate::autograd::IndexRule::Windows {
                dim,
                size: *size,
                // A larger step selects the very same single window. Avoid
                // overflowing the inactive stride of a noncontiguous seed.
                step: step.min(output_size),
            })
        })?;
        Ok(value)
    }

    /// Sum image patches in [N, C*KH*KW, L] or [C*KH*KW, L] column order.
    /// Options select output layout, window stride, symmetric padding and dilation.
    pub fn fold2d(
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
        if x.device().is_cuda() {
            let y = super::spatial_cuda::fold_image(&x, output_size, kernel_size, options)?;
            return if self.rank() == 2 {
                y.squeeze(0)
            } else {
                Ok(y)
            };
        }
        let y = cpu::fold_image(&x, output_size, kernel_size, options)?;
        #[cfg(feature = "autograd")]
        let y = y.record([&x], || {
            Ok(VjpRule::Interpolation(
                crate::autograd::InterpolationRule::fold(output_size, kernel_size, options),
            ))
        })?;
        if self.rank() == 2 {
            y.squeeze(0)
        } else {
            Ok(y)
        }
    }
}
