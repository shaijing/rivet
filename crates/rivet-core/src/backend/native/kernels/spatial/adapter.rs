//! Adapt validated tensors to the native batched NCHW kernel interface.
use super::{CpuInput, CpuOutput};
use crate::backend::native::adapter::{native_input, native_output};
use crate::{
    ConvOptions, Error, GridSampleOptions, Layout, Pool2dOptions, ResizeMode, ResizeOptions,
    Result, Shape, SpatialLayout, Tensor,
};

fn image(
    x: &Tensor,
    layout: SpatialLayout,
    apply: impl FnOnce(CpuInput<'_>) -> Result<CpuOutput>,
) -> Result<Tensor> {
    let batched;
    let input = if x.rank() == 3 {
        batched = x.unsqueeze(0)?;
        &batched
    } else {
        x
    };
    let nchw;
    let input = match layout {
        SpatialLayout::ChannelsFirst => input,
        SpatialLayout::ChannelsLast => {
            nchw = input.permute(&[0, 3, 1, 2])?;
            &nchw
        }
    };
    let output = native_output(apply(native_input(input)?)?)?;
    if x.rank() == 3 {
        output.squeeze(0)
    } else {
        Ok(output)
    }
}

fn signal(
    x: &Tensor,
    layout: SpatialLayout,
    apply: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let axis = x.rank()
        - if layout == SpatialLayout::ChannelsFirst {
            1
        } else {
            2
        };
    apply(&x.unsqueeze(axis)?)?.squeeze(axis)
}

pub(super) fn pool(x: &Tensor, options: Pool2dOptions, average: Option<bool>) -> Result<Tensor> {
    image(x, options.layout, |input| {
        super::pool(input, options, average)
    })
}

pub(super) fn adaptive(
    x: &Tensor,
    size: [usize; 2],
    layout: SpatialLayout,
    average: bool,
) -> Result<Tensor> {
    image(x, layout, |input| {
        super::adaptive(input, size, layout, average)
    })
}

pub(super) fn resize1d(x: &Tensor, size: usize, options: ResizeOptions) -> Result<Tensor> {
    signal(x, options.layout, |x| resize(x, [1, size], options))
}

pub(super) fn resize(x: &Tensor, size: [usize; 2], options: ResizeOptions) -> Result<Tensor> {
    if options.mode == ResizeMode::Linear && !x.dtype().is_float() {
        return Err(Error::UnsupportedDTypeForOp {
            op: "interpolate2d",
            dtype: x.dtype(),
        });
    }
    image(x, options.layout, |input| {
        super::resize(input, size, options)
    })
}

pub(super) fn grid(x: &Tensor, grid: &Tensor, options: GridSampleOptions) -> Result<Tensor> {
    let batched;
    let grid = if grid.rank() == 3 {
        batched = grid.unsqueeze(0)?;
        &batched
    } else {
        grid
    };
    image(x, options.layout, |input| {
        super::grid(input, native_input(grid)?, options)
    })
}

pub(super) fn conv(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<2>,
    transpose: bool,
) -> Result<Tensor> {
    image(x, options.layout, |input| {
        super::conv(
            input,
            native_input(weight)?,
            bias.map(native_input).transpose()?,
            options,
            transpose,
        )
    })
}

pub(super) fn conv1d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<1>,
    transpose: bool,
) -> Result<Tensor> {
    let opts = ConvOptions {
        stride: [1, options.stride[0]],
        padding: [0, options.padding[0]],
        dilation: [1, options.dilation[0]],
        output_padding: [0, options.output_padding[0]],
        groups: options.groups,
        layout: options.layout,
    };
    signal(x, options.layout, |x| {
        conv(x, &weight.unsqueeze(2)?, bias, opts, transpose)
    })
}

pub(super) fn fold(x: &Tensor, dim: isize, shape: Shape, step: usize) -> Result<Tensor> {
    let dim = crate::tensor::resolve_axis(dim, shape.rank())?;
    let windows = Layout::contiguous(&shape)
        .as_ref()
        .unfold(dim, x.dims()[shape.rank()], step)?;
    super::fold(native_input(x)?, windows.as_ref(), shape.dims()).and_then(native_output)
}

pub(super) fn fold2d(
    x: &Tensor,
    size: [usize; 2],
    kernel: [usize; 2],
    options: ConvOptions<2>,
) -> Result<Tensor> {
    let apply = |x: &Tensor| {
        super::fold_image(native_input(x)?, size, kernel, options).and_then(native_output)
    };
    if x.rank() == 2 {
        apply(&x.unsqueeze(0)?)?.squeeze(0)
    } else {
        apply(x)
    }
}
