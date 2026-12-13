//! Spatial CUDA compositions. The image wrapper presents NCHW views.
use super::Tensor;
use crate::cpu_backend::spatial;
use crate::{ConvOptions, DType, Error, Pool2dOptions, Result, SpatialLayout, TensorIndex};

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

pub(super) fn conv(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<2>,
    transpose: bool,
) -> Result<Tensor> {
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
        let features = product(ci, area)?;
        let locations = product(batch, product(oh, ow)?)?;
        // Put images and output positions on the same matrix axis. One GEMM
        // per group reuses its weight matrix for every image. In backward,
        // that axis is contracted directly to produce the weight gradient.
        let columns = windows
            .slice(&[TensorIndex::Ellipsis, step(dy), step(dx)])?
            .reshape([batch, groups, ci, oh, ow, kh, kw])?
            .permute(&[1, 2, 5, 6, 0, 3, 4])?
            .reshape([groups, features, locations])?;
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
