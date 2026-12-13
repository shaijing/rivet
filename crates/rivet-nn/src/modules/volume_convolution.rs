//! Depth-axis lowering for volume convolution. Slice products use the same
//! Conv2d backends as image convolutions.

use rivet_core::{ConvOptions, Error, Result, SpatialLayout, Tensor};

use crate::invalid;

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::ShapeElementCountOverflow)
}

fn sum(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::ShapeElementCountOverflow)
}

pub(super) fn convolve(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<3>,
    transpose: bool,
) -> Result<Tensor> {
    let unbatched = input.rank() == 4;
    let input = match input.rank() {
        4 => input.unsqueeze(0)?,
        5 => input.clone(),
        _ => return Err(invalid("Conv3d", "expected a rank-four or rank-five input")),
    };
    let input = match options.layout {
        SpatialLayout::ChannelsFirst => input,
        SpatialLayout::ChannelsLast => input.permute(&[0, 4, 1, 2, 3])?,
    };
    let &[batch, channels, depth, height, width] = input.dims() else {
        unreachable!("canonical volume");
    };
    let &[_, _, kernel, _, _] = weight.dims() else {
        return Err(invalid("Conv3d", "expected rank-five weights"));
    };
    if depth == 0 || height == 0 || width == 0 || kernel == 0 {
        return Err(invalid("Conv3d", "spatial dimensions must be positive"));
    }
    let [sd, sh, sw] = options.stride;
    let [pd, ph, pw] = options.padding;
    let [dd, dh, dw] = options.dilation;
    let [od, oh, ow] = options.output_padding;
    let span = sum(product(kernel - 1, dd)?, 1)?;
    let planar = ConvOptions {
        stride: [sh, sw],
        padding: [ph, pw],
        dilation: [dh, dw],
        output_padding: [oh, ow],
        groups: options.groups,
        layout: SpatialLayout::ChannelsFirst,
    };

    let output = if transpose {
        let images = input.permute(&[0, 2, 1, 3, 4])?.reshape([
            product(batch, depth)?,
            channels,
            height,
            width,
        ])?;
        let mut slices = Vec::with_capacity(kernel);
        for tap in 0..kernel {
            slices.push(images.conv_transpose2d(&weight.get_on_dim(2, tap)?, None, planar)?);
        }
        let [_, channels_out, h, w] = *slices[0].dims() else {
            unreachable!("canonical image batch");
        };
        let slices: Vec<_> = slices.iter().collect();
        let patches = Tensor::stack(&slices, 4)?
            .reshape([batch, depth, channels_out, h, w, kernel])?
            .permute(&[0, 2, 1, 3, 4, 5])?;
        let patches = if dd == 1 {
            patches
        } else {
            patches
                .unsqueeze(6)?
                .pad_with_zeros(6, 0, dd - 1)?
                .flatten(5, 6)?
                .narrow(5, 0, span)?
        };
        let folded = sum(product(depth - 1, sd)?, span)?;
        let padded = sum(folded, od)?;
        let extent = padded
            .checked_sub(product(pd, 2)?)
            .filter(|&extent| extent != 0)
            .ok_or_else(|| invalid("ConvTranspose3d", "depth output is empty"))?;
        patches
            .fold(2, folded, sd)?
            .pad_with_zeros(2, 0, od)?
            .narrow(2, pd, extent)?
    } else {
        let padded = sum(depth, product(pd, 2)?)?;
        if padded < span {
            return Err(invalid("Conv3d", "depth kernel exceeds padded input"));
        }
        let extent = (padded - span) / sd + 1;
        let windows = input
            .pad_with_zeros(2, pd, pd)?
            .unfold(2, span, sd)?
            .permute(&[0, 2, 1, 3, 4, 5])?;
        let output_slice = |tap| {
            windows
                .get_on_dim(5, tap * dd)?
                .reshape([product(batch, extent)?, channels, height, width])?
                .conv2d(&weight.get_on_dim(2, tap)?, None, planar)
        };
        let mut images = output_slice(0)?;
        for tap in 1..kernel {
            images = images.add(&output_slice(tap)?)?;
        }
        let [_, channels_out, h, w] = *images.dims() else {
            unreachable!("canonical image batch");
        };
        images
            .reshape([batch, extent, channels_out, h, w])?
            .permute(&[0, 2, 1, 3, 4])?
    };
    let output = if let Some(bias) = bias {
        let channels = output.dim(1)?;
        if bias.dims() != [channels] {
            return Err(invalid(
                "Conv3d",
                "bias must contain one value per output channel",
            ));
        }
        output.broadcast_add(&bias.reshape([1, channels, 1, 1, 1])?)?
    } else {
        output
    };
    let output = match options.layout {
        SpatialLayout::ChannelsFirst => output,
        SpatialLayout::ChannelsLast => output.permute(&[0, 2, 3, 4, 1])?,
    };
    if unbatched {
        output.squeeze(0)?.contiguous()
    } else {
        output.contiguous()
    }
}
