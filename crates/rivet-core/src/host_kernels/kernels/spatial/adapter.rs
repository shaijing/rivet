//! Adapt validated tensors to the host batched NCHW kernel interface.
use super::{HostInput, HostOutput};
use crate::host_kernels::adapter::{host_input, host_output};
use crate::{ConvOptions, Pool2dOptions, Result, SpatialLayout, Tensor};
fn image(
    x: &Tensor,
    layout: SpatialLayout,
    apply: impl FnOnce(HostInput<'_>) -> Result<HostOutput>,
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
    let output = host_output(apply(host_input(input)?)?)?;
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
            host_input(weight)?,
            bias.map(host_input).transpose()?,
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
