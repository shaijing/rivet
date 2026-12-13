//! Spatial CUDA compositions. The image wrapper presents NCHW views.
use super::Tensor;
#[cfg(feature = "nvidia-cuda")]
use crate::TensorIndex;
use crate::cpu_backend::spatial;
use crate::{ConvOptions, DType, Error, Pool2dOptions, Result, SpatialLayout};

fn image_layout(x: Tensor, layout: SpatialLayout) -> Result<Tensor> {
    match layout {
        SpatialLayout::ChannelsFirst => x.contiguous(),
        SpatialLayout::ChannelsLast => x.permute(&[0, 2, 3, 1])?.contiguous(),
    }
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::ShapeElementCountOverflow)
}

fn extend(x: &Tensor, axis: usize, factor: usize) -> Result<Tensor> {
    if factor == 1 {
        return Ok(x.clone());
    }
    let width = product(x.dims()[axis] - 1, factor)?
        .checked_add(1)
        .ok_or(Error::ShapeElementCountOverflow)?;
    x.unsqueeze(axis + 1)?
        .pad_with_zeros(axis + 1, 0, factor - 1)?
        .flatten(axis, axis + 1)?
        .narrow(axis, 0, width)
}

// Inverse of the two window views used to form the GEMM input. Restore
// dilation by inserting zero taps, then accumulate each axis with fold.
fn overlap_add(columns: Tensor, options: ConvOptions<2>, output: [usize; 2]) -> Result<Tensor> {
    let mut x = columns;
    for axis in [1usize, 0] {
        let last = x.rank() - 1;
        x = extend(&x, last, options.dilation[axis])?;
        let dim = axis + 2;
        let size = product(x.dims()[dim] - 1, options.stride[axis])?
            .checked_add(x.dims()[last])
            .ok_or(Error::ShapeElementCountOverflow)?;
        let pad = options.padding[axis];
        let required = output[axis]
            .checked_add(pad)
            .ok_or(Error::ShapeElementCountOverflow)?;
        x = x
            .fold(dim, size, options.stride[axis])?
            .pad_with_zeros(dim, 0, required.saturating_sub(size))?
            .narrow(dim, pad, output[axis])?;
    }
    Ok(x)
}

pub(super) fn fold_image(
    x: &Tensor,
    output: [usize; 2],
    kernel: [usize; 2],
    options: ConvOptions<2>,
) -> Result<Tensor> {
    let [h, w] = output;
    let [kh, kw] = kernel;
    if options.groups != 1 || options.output_padding != [0, 0] || h == 0 || w == 0 {
        return Err(Error::InvalidArgument {
            op: "fold2d",
            reason: "invalid groups, output padding or size",
        });
    }
    let windows = |d: usize| {
        spatial::forward_len(
            output[d],
            kernel[d],
            options.stride[d],
            options.padding[d],
            options.dilation[d],
        )
    };
    let (oh, ow) = (windows(0)?, windows(1)?);
    let area = product(kh, kw)?;
    if !x.dims()[1].is_multiple_of(area) || product(oh, ow)? != x.dims()[2] {
        return Err(Error::InvalidArgument {
            op: "fold2d",
            reason: "invalid columns shape",
        });
    }
    let patches = x
        .reshape([x.dims()[0], x.dims()[1] / area, kh, kw, oh, ow])?
        .permute(&[0, 1, 4, 5, 2, 3])?;
    image_layout(overlap_add(patches, options, output)?, options.layout)
}

#[cfg(feature = "nvidia-cuda")]
fn convolution_columns(
    x: &Tensor,
    [kh, kw]: [usize; 2],
    [oh, ow]: [usize; 2],
    options: ConvOptions<2>,
) -> Result<Tensor> {
    let [batch, channels, _, _] = *x.dims() else {
        unreachable!("canonical image");
    };
    let groups = options.groups;
    let ci = channels / groups;
    let [ph, pw] = options.padding;
    let span = |k: usize, d: usize| {
        product(k - 1, d)?
            .checked_add(1)
            .ok_or(Error::ShapeElementCountOverflow)
    };
    let [dy, dx] = options.dilation;
    let windows = x
        .pad(&[(ph, ph), (pw, pw)], crate::PadMode::Zero)?
        .unfold(2, span(kh, dy)?, options.stride[0])?
        .unfold(3, span(kw, dx)?, options.stride[1])?;
    let step = |d: usize| TensorIndex::Slice {
        start: None,
        stop: None,
        step: d.min(isize::MAX as usize) as isize,
    };
    let features = product(ci, product(kh, kw)?)?;
    let locations = product(batch, product(oh, ow)?)?;
    // Put images and positions on the same matrix axis.
    windows
        .narrow(2, 0, oh)?
        .narrow(3, 0, ow)?
        .slice(&[TensorIndex::Ellipsis, step(dy), step(dx)])?
        .reshape([batch, groups, ci, oh, ow, kh, kw])?
        .permute(&[1, 2, 5, 6, 0, 3, 4])?
        .reshape([groups, features, locations])
}

#[cfg(feature = "nvidia-cuda")]
pub(super) fn conv(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<2>,
    transpose: bool,
) -> Result<Tensor> {
    if matches!(x.dtype(), DType::F16 | DType::BF16) {
        let bias = bias.map(|bias| bias.to_dtype(DType::F32)).transpose()?;
        return conv(
            &x.to_dtype(DType::F32)?,
            &weight.to_dtype(DType::F32)?,
            bias.as_ref(),
            options,
            transpose,
        )?
        .to_dtype(x.dtype());
    }
    let [batch, outputs, oh, ow] = spatial::conv_shape(x, weight, bias, options, transpose)?;
    let [_, channels, h, w] = *x.dims() else {
        unreachable!()
    };
    let [_, _, kh, kw] = *weight.dims() else {
        unreachable!()
    };
    let groups = options.groups;
    let ci = channels / groups;
    let co = outputs / groups;
    let area = product(kh, kw)?;
    let result = if transpose {
        let locations = product(h, w)?;
        let a = x.reshape([batch, groups, ci, locations])?;
        let b = weight.reshape([groups, ci, product(co, area)?])?.t()?;
        let columns = b
            .broadcast_matmul(&a)?
            .reshape([batch, outputs, kh, kw, h, w])?
            .permute(&[0, 1, 4, 5, 2, 3])?;
        overlap_add(columns, options, [oh, ow])?
    } else {
        let features = product(ci, area)?;
        let columns = convolution_columns(x, [kh, kw], [oh, ow], options)?;
        weight
            .reshape([groups, co, features])?
            .broadcast_matmul(&columns)?
            .reshape([outputs, batch, oh, ow])?
            .permute(&[1, 0, 2, 3])?
    };
    let result = match bias {
        Some(b) => result.broadcast_add(&b.reshape([1, outputs, 1, 1])?)?,
        None => result,
    };
    image_layout(result, options.layout)
}

pub(super) fn pool(x: &Tensor, options: Pool2dOptions, average: Option<bool>) -> Result<Tensor> {
    let [kh, kw] = options.kernel_size;
    let [ph, pw] = options.padding;
    for d in 0..2 {
        if options.padding[d] > options.kernel_size[d] / 2 {
            return Err(Error::InvalidArgument {
                op: "pool2d",
                reason: "padding exceeds half the kernel",
            });
        }
        spatial::forward_len(
            x.dims()[d + 2],
            options.kernel_size[d],
            options.stride[d],
            options.padding[d],
            1,
        )?;
    }
    let windows = |x: &Tensor| {
        x.unfold(2, kh, options.stride[0])?
            .unfold(3, kw, options.stride[1])
    };
    let padding = [(ph, ph), (pw, pw)];
    let result = if let Some(include) = average {
        let wide = x.to_dtype(DType::F64)?;
        let total =
            windows(&wide.pad(&padding, crate::PadMode::Zero)?)?.sum_dims(&[4, 5], false)?;
        let value = if include || (ph == 0 && pw == 0) {
            total.div_scalar(product(kh, kw)? as f64)?
        } else {
            let mask = Tensor::ones(&x.dims()[2..], DType::F64, x.device())?.reshape([
                1,
                1,
                x.dims()[2],
                x.dims()[3],
            ])?;
            let valid =
                windows(&mask.pad(&padding, crate::PadMode::Zero)?)?.sum_dims(&[4, 5], false)?;
            total.broadcast_div(&valid)?
        };
        value.to_dtype(x.dtype())?
    } else {
        let padded = match x.dtype() {
            DType::F32 => x.pad_constant(&padding, f32::NEG_INFINITY)?,
            DType::F64 => x.pad_constant(&padding, f64::NEG_INFINITY)?,
            dtype => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "max_pool2d",
                    dtype,
                });
            }
        };
        windows(&padded)?.max_dims(&[4, 5], false)?
    };
    image_layout(result, options.layout)
}

pub(super) fn adaptive(
    x: &Tensor,
    size: [usize; 2],
    layout: SpatialLayout,
    avg: bool,
) -> Result<Tensor> {
    let [oh, ow] = size;
    if oh == 0 || ow == 0 {
        return Err(Error::InvalidArgument {
            op: "adaptive_pool2d",
            reason: "output size must be positive",
        });
    }
    let mut rows = Vec::new();
    rows.try_reserve_exact(oh)
        .map_err(|_| Error::ShapeElementCountOverflow)?;
    for y in 0..oh {
        let ys = spatial::adaptive_range(x.dims()[2], oh, y);
        let strip = x.narrow(2, ys.start, ys.len())?;
        let mut columns = Vec::new();
        columns
            .try_reserve_exact(ow)
            .map_err(|_| Error::ShapeElementCountOverflow)?;
        for col in 0..ow {
            let xs = spatial::adaptive_range(x.dims()[3], ow, col);
            let values = strip.narrow(3, xs.start, xs.len())?;
            columns.push(if avg {
                values.mean_dims(&[2, 3], false)?
            } else {
                values.max_dims(&[2, 3], false)?
            });
        }
        rows.push(Tensor::stack(&columns.iter().collect::<Vec<_>>(), 2)?);
    }
    image_layout(Tensor::stack(&rows.iter().collect::<Vec<_>>(), 2)?, layout)
}

pub(super) fn resize(
    x: &Tensor,
    size: [usize; 2],
    options: crate::ResizeOptions,
) -> Result<Tensor> {
    use crate::ResizeMode;
    let linear = options.mode == ResizeMode::Linear;
    if size.contains(&0)
        || (options.align_corners && options.antialias)
        || (!linear && (options.align_corners || options.antialias))
    {
        return Err(Error::InvalidArgument {
            op: "interpolate",
            reason: "invalid size or mode options",
        });
    }
    let mut result = if linear {
        x.to_dtype(DType::F64)?
    } else {
        x.clone()
    };
    for (d, output) in size.into_iter().enumerate() {
        let dim = d + 2;
        let input = x.dims()[dim];
        if !linear {
            let exact = options.mode == ResizeMode::NearestExact;
            let indices = Tensor::from_exact_iter(
                (0..output).map(|i| spatial::nearest(i, input, output, exact) as i64),
                output,
                x.device(),
            )?;
            result = result.index_select(&indices, dim)?;
        } else {
            let mut parts = Vec::new();
            parts
                .try_reserve_exact(output)
                .map_err(|_| Error::ShapeElementCountOverflow)?;
            for i in 0..output {
                let taps = spatial::taps(i, input, output, options);
                let mut total = 0.;
                let mut value: Option<Tensor> = None;
                for (pos, weight) in taps {
                    let term = result.narrow(dim, pos, 1)?.mul_scalar(weight)?;
                    total += weight;
                    value = Some(match value {
                        None => term,
                        Some(sum) => sum.add(&term)?,
                    });
                }
                parts.push(value.ok_or(Error::StorageOutOfBounds)?.div_scalar(total)?);
            }
            result = Tensor::cat(&parts.iter().collect::<Vec<_>>(), dim)?;
        }
    }
    image_layout(result.to_dtype(x.dtype())?, options.layout)
}

pub(super) fn grid(x: &Tensor, grid: &Tensor, options: crate::GridSampleOptions) -> Result<Tensor> {
    use crate::{GridPadding, ResizeMode};
    let [n, c, h, w] = *x.dims() else {
        unreachable!()
    };
    let [b, oh, ow, components] = *grid.dims() else {
        unreachable!()
    };
    if n != b || components != 2 || options.mode == ResizeMode::NearestExact {
        return Err(Error::InvalidArgument {
            op: "grid_sample_2d",
            reason: "expected matching batch, two coordinates and nearest or bilinear mode",
        });
    }
    let pixels = product(oh, ow)?;
    let source = x.reshape([n, c, product(h, w)?])?;
    let coordinate = |axis: usize, size: usize| -> Result<Tensor> {
        let v = grid
            .get_on_dim(3, axis)?
            .reshape([n, 1, pixels])?
            .to_dtype(DType::F64)?;
        let mut v = v
            .is_nan()?
            .where_cond(&Tensor::full(-1f64, (), x.device())?, &v)?;
        if options.padding == GridPadding::Reflection {
            let phase = v.add_scalar(1f64)?.remainder_scalar(4f64)?;
            v = phase.sub_scalar(2f64)?.abs()?.affine(-1., 1.)?;
        }
        let extent = (size - 1) as f64;
        let v = if options.align_corners {
            v.add_scalar(1f64)?.mul_scalar(extent * 0.5)?
        } else {
            v.add_scalar(1f64)?.affine(size as f64 * 0.5, -0.5)?
        };
        if options.padding == GridPadding::Zeros {
            Ok(v)
        } else {
            v.clamp(0f64, extent)
        }
    };
    let sx = coordinate(0, w)?;
    let sy = coordinate(1, h)?;
    let sample = |iy: &Tensor, ix: &Tensor| -> Result<Tensor> {
        let valid = iy
            .ge_scalar(0f64)?
            .logical_and(&iy.lt_scalar(h as f64)?)?
            .logical_and(&ix.ge_scalar(0f64)?)?
            .logical_and(&ix.lt_scalar(w as f64)?)?;
        let ids = iy.mul_scalar(w as f64)?.add(ix)?;
        #[cfg(feature = "autograd")]
        let ids = ids.detach();
        let ids = valid
            .where_cond(&ids, &ids.zeros_like()?)?
            .to_dtype(DType::I64)?
            .broadcast_as([n, c, pixels])?;
        let values = source.gather(&ids, 2)?;
        valid.where_cond(&values, &Tensor::zeros((), x.dtype(), x.device())?)
    };
    let values = if options.mode == ResizeMode::Nearest {
        sample(&sy.round()?, &sx.round()?)?
    } else {
        let x0 = sx.floor()?;
        let y0 = sy.floor()?;
        let dx = sx.sub(&x0)?;
        let dy = sy.sub(&y0)?;
        let mut result = Tensor::zeros([n, c, pixels], DType::F64, x.device())?;
        for (iy, wy) in [(&y0, dy.affine(-1., 1.)?), (&y0.add_scalar(1f64)?, dy)] {
            for (ix, wx) in [
                (&x0, dx.affine(-1., 1.)?),
                (&x0.add_scalar(1f64)?, dx.clone()),
            ] {
                let weight = wx.mul(&wy)?;
                let term = sample(iy, ix)?
                    .to_dtype(DType::F64)?
                    .broadcast_mul(&weight)?;
                result = result.add(
                    &weight
                        .gt_scalar(0f64)?
                        .where_cond(&term, &Tensor::zeros((), DType::F64, x.device())?)?,
                )?;
            }
        }
        result.to_dtype(x.dtype())?
    };
    image_layout(values.reshape([n, c, oh, ow])?, options.layout)
}

#[cfg(feature = "nvidia-cuda")]
use crate::{
    Storage,
    cuda_backend::cudnn::{self, Direction},
};

#[cfg(feature = "nvidia-cuda")]
fn convolution_value(input: &Tensor) -> Tensor {
    #[cfg(feature = "autograd")]
    if input.requires_grad() {
        // SpatialRule records this native operation against the original inputs.
        return input.with_history(None);
    }
    input.clone()
}

#[cfg(feature = "nvidia-cuda")]
fn native_convolution(
    direction: Direction,
    lhs: &Tensor,
    rhs: &Tensor,
    shapes: [[usize; 4]; 3],
    options: ConvOptions<2>,
    channels_last: bool,
) -> Result<Option<Tensor>> {
    if !cudnn::available() || lhs.elem_count() == 0 || rhs.elem_count() == 0 {
        return Ok(None);
    }
    // The legacy cuDNN filter descriptor uses the same physical order as
    // its tensor format. In NHWC a canonical OIHW filter is packed as OHWI.
    let pack = |t: &Tensor| {
        if channels_last {
            convolution_value(t).permute(&[0, 2, 3, 1])
        } else {
            Ok(convolution_value(t))
        }
    };
    let (lhs, rhs) = (pack(lhs)?, pack(rhs)?);
    let (Storage::Cuda(a), Storage::Cuda(b)) = (lhs.storage(), rhs.storage()) else {
        return Err(Error::DeviceMismatch);
    };
    let Some((output, shape)) = cudnn::convolution(
        (a, lhs.layout()),
        (b, rhs.layout()),
        direction,
        shapes,
        options,
        channels_last,
    )?
    else {
        return Ok(None);
    };
    let output = Tensor::from_exact_owned_storage(Storage::Cuda(output), shape)?;
    Ok(Some(if channels_last {
        output.permute(&[0, 3, 1, 2])?
    } else {
        output
    }))
}

// cuDNN's backward-data represents a transposed convolution only if its
// ordinary forward descriptor yields the original transpose input size.
#[cfg(feature = "nvidia-cuda")]
fn adjoint_shapes_match(x: [usize; 4], w: [usize; 4], y: [usize; 4], o: ConvOptions<2>) -> bool {
    (0..2).all(|axis| {
        let padded = x[axis + 2] as u128 + 2 * o.padding[axis] as u128;
        let kernel = (w[axis + 2] - 1) as u128 * o.dilation[axis] as u128 + 1;
        padded >= kernel && (padded - kernel) / o.stride[axis] as u128 + 1 == y[axis + 2] as u128
    })
}

#[cfg(feature = "nvidia-cuda")]
pub(super) fn try_native_conv(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<2>,
    transpose: bool,
    compute: Option<DType>,
) -> Result<Option<Tensor>> {
    let output_shape = spatial::conv_shape(x, weight, bias, options, transpose)?;
    let input_shape = x.dims().try_into().expect("canonical convolution input");
    let weight_shape = weight
        .dims()
        .try_into()
        .expect("validated convolution weight");
    if !cudnn::available() {
        return Ok(None);
    }
    let rounded;
    let (x, weight) = if let Some(compute) = compute {
        rounded = (
            convolution_value(x).to_dtype(compute)?,
            convolution_value(weight).to_dtype(compute)?,
        );
        (&rounded.0, &rounded.1)
    } else {
        (x, weight)
    };
    let channels_last = options.layout == SpatialLayout::ChannelsLast;
    let output = if transpose {
        if !adjoint_shapes_match(output_shape, weight_shape, input_shape, options) {
            return Ok(None);
        }
        native_convolution(
            Direction::Input,
            weight,
            x,
            [output_shape, weight_shape, input_shape],
            options,
            channels_last,
        )?
    } else {
        native_convolution(
            Direction::Forward,
            x,
            weight,
            [input_shape, weight_shape, output_shape],
            options,
            channels_last,
        )?
    };
    let Some(mut output) = output else {
        return Ok(None);
    };
    if compute.is_some() {
        output = output.to_dtype(DType::F32)?;
    }
    if let Some(bias) = bias {
        let bias = convolution_value(bias).reshape([1, output_shape[1], 1, 1])?;
        output = if matches!(output.dtype(), DType::F16 | DType::BF16) {
            output
                .to_dtype(DType::F32)?
                .broadcast_add(&bias.to_dtype(DType::F32)?)?
                .to_dtype(output.dtype())?
        } else {
            output.broadcast_add(&bias)?
        };
    }
    Ok(Some(image_layout(output, options.layout)?))
}

#[cfg(all(feature = "nvidia-cuda", feature = "autograd"))]
pub(crate) fn convolution_adjoint(
    g: &Tensor,
    other: &Tensor,
    target: [usize; 4],
    options: ConvOptions<2>,
    transpose: bool,
    input_grad: bool,
) -> Result<Tensor> {
    let grad_shape = g.dims().try_into().expect("canonical convolution seed");
    let factor_shape = other
        .dims()
        .try_into()
        .expect("canonical convolution factor");
    let channels_last = options.layout == SpatialLayout::ChannelsLast;
    let native = match (transpose, input_grad) {
        (false, true) => native_convolution(
            Direction::Input,
            other,
            g,
            [target, factor_shape, grad_shape],
            options,
            channels_last,
        )?,
        (false, false) => native_convolution(
            Direction::Weight,
            other,
            g,
            [factor_shape, target, grad_shape],
            options,
            channels_last,
        )?,
        (true, true) if adjoint_shapes_match(grad_shape, factor_shape, target, options) => {
            native_convolution(
                Direction::Forward,
                g,
                other,
                [grad_shape, factor_shape, target],
                options,
                channels_last,
            )?
        }
        (true, false) if adjoint_shapes_match(grad_shape, target, factor_shape, options) => {
            native_convolution(
                Direction::Weight,
                g,
                other,
                [grad_shape, target, factor_shape],
                options,
                channels_last,
            )?
        }
        _ => None,
    };
    if let Some(output) = native {
        return output.contiguous();
    }
    let canonical = ConvOptions {
        layout: SpatialLayout::ChannelsFirst,
        output_padding: [0; 2],
        ..options
    };
    match (transpose, input_grad) {
        (true, true) => conv(g, other, None, canonical, false)?
            .narrow(2, 0, target[2])?
            .narrow(3, 0, target[3])?
            .contiguous(),
        (true, false) => weight_gradient(other, g, target, canonical),
        (false, false) => weight_gradient(g, other, target, canonical),
        (false, true) => {
            let [batch, channels, h, w] = target;
            let [_, outputs, oh, ow] = grad_shape;
            let [_, ci, kh, kw] = factor_shape;
            let groups = options.groups;
            let features = product(ci, product(kh, kw)?)?;
            let locations = product(batch, product(oh, ow)?)?;
            let seed = g
                .permute(&[1, 0, 2, 3])?
                .reshape([groups, outputs / groups, locations])?;
            let columns = other
                .reshape([groups, outputs / groups, features])?
                .t()?
                .broadcast_matmul(&seed)?
                .reshape([channels, kh, kw, batch, oh, ow])?
                .permute(&[3, 0, 4, 5, 1, 2])?;
            overlap_add(columns, options, [h, w])?.contiguous()
        }
    }
}

#[cfg(all(feature = "nvidia-cuda", feature = "autograd"))]
fn weight_gradient(
    g: &Tensor,
    input: &Tensor,
    target: [usize; 4],
    options: ConvOptions<2>,
) -> Result<Tensor> {
    let [batch, outputs, oh, ow] = *g.dims() else {
        unreachable!("canonical convolution seed")
    };
    let [_, _, kh, kw] = target;
    let locations = product(batch, product(oh, ow)?)?;
    let columns = convolution_columns(input, [kh, kw], [oh, ow], options)?;
    let seed =
        g.permute(&[1, 0, 2, 3])?
            .reshape([options.groups, outputs / options.groups, locations])?;
    seed.broadcast_matmul(&columns.t()?)?.reshape(target)
}
