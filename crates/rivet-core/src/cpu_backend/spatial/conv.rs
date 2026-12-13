use super::*;
use crate::ConvOptions;

#[derive(Clone, Copy)]
struct Axis {
    input: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
}

impl Axis {
    fn new(input: usize, kernel: usize, opts: ConvOptions<2>, axis: usize) -> Self {
        Self {
            input,
            kernel,
            stride: opts.stride[axis],
            padding: opts.padding[axis],
            dilation: opts.dilation[axis],
        }
    }

    fn output(self, transpose: bool, extra: usize) -> Result<usize> {
        let Self {
            input,
            kernel,
            stride,
            padding,
            dilation,
        } = self;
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

    // Visit only in-bounds pairs (kernel position, input coordinate).
    // Checked output geometry bounds the products and sums below.
    fn taps(self, dst: usize, transpose: bool) -> impl Iterator<Item = (usize, usize)> {
        let origin = if transpose {
            dst + self.padding
        } else {
            dst * self.stride
        };
        (0..self.kernel).filter_map(move |k| {
            let delta = k * self.dilation;
            let i = if transpose {
                let distance = origin.checked_sub(delta)?;
                if !distance.is_multiple_of(self.stride) {
                    return None;
                }
                distance / self.stride
            } else {
                (origin + delta).checked_sub(self.padding)?
            };
            (i < self.input).then_some((k, i))
        })
    }
}

pub(crate) fn conv_shape(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<2>,
    transpose: bool,
) -> Result<[usize; 4]> {
    let [a, b, kh, kw] = *weight.dims() else {
        return Err(Error::InvalidRank {
            expected: 4,
            actual: weight.rank(),
        });
    };
    let [batch, channels, h, w] = *x.dims() else {
        unreachable!("canonical image")
    };
    let groups = options.groups;
    if groups == 0 || channels == 0 || a == 0 || b == 0 || !channels.is_multiple_of(groups) {
        return Err(invalid(
            "conv",
            "groups and channels must be positive and groups must divide input channels",
        ));
    }
    let per_input = channels / groups;
    let outputs = if transpose {
        if a != channels {
            return Err(invalid("conv_transpose", "weight input channels mismatch"));
        }
        b.checked_mul(groups)
            .ok_or(Error::ShapeElementCountOverflow)?
    } else {
        if b != per_input || !a.is_multiple_of(groups) {
            return Err(invalid("conv", "weight channels mismatch for groups"));
        }
        a
    };
    if bias.is_some_and(|b| b.dims() != [outputs]) {
        return Err(invalid(
            "conv",
            "bias must contain one value per output channel",
        ));
    }
    let rows = Axis::new(h, kh, options, 0);
    let cols = Axis::new(w, kw, options, 1);
    let shape = [
        batch,
        outputs,
        rows.output(transpose, options.output_padding[0])?,
        cols.output(transpose, options.output_padding[1])?,
    ];
    Ok(shape)
}

pub(crate) fn conv(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<2>,
    transpose: bool,
) -> Result<Tensor> {
    let shape = conv_shape(x, weight, bias, options, transpose)?;
    product(x, weight, bias, options, transpose, shape)
}

// The input pullback is the same product with the incidence relation
// reversed. Its exact destination extent is known from the forward input.
fn product(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<2>,
    transpose: bool,
    shape: [usize; 4],
) -> Result<Tensor> {
    let rows = Axis::new(x.dims()[2], weight.dims()[2], options, 0);
    let cols = Axis::new(x.dims()[3], weight.dims()[3], options, 1);
    let per_input = x.dims()[1] / options.groups;
    let per_output = shape[1] / options.groups;
    floats!(x, |T| image::<T, _>(x, |src| image::<T, _>(
        weight,
        |weights| {
            let run = |bias: Option<(&[T], &Layout)>| {
                write(x, shape, options.layout, |n, oc, y, column| {
                    let mut sum = bias.map_or(0., |(v, l)| {
                        ReduceElement::to_f64(v[l.start_offset() + oc * l.stride()[0]])
                    });
                    let group = oc / per_output;
                    let first = group * per_input;
                    for (ky, iy) in rows.taps(y, transpose) {
                        for (kx, ix) in cols.taps(column, transpose) {
                            for local in 0..per_input {
                                let ic = first + local;
                                let filter = if transpose {
                                    weights.at(ic, oc - group * per_output, ky, kx)
                                } else {
                                    weights.at(oc, local, ky, kx)
                                };
                                sum += ReduceElement::to_f64(src.at(n, ic, iy, ix))
                                    * ReduceElement::to_f64(filter);
                            }
                        }
                    }
                    <T as ReduceElement>::from_f64(sum)
                })
            };
            match bias {
                Some(b) => b.with_cpu_storage_inner(|storage, l| {
                    run(Some((T::cpu_storage_ref_as_slice(storage)?, l)))
                }),
                None => run(None),
            }
        }
    )))
}

#[cfg(feature = "autograd")]
pub(crate) fn conv_input_grad(
    grad: &Tensor,
    weight: &Tensor,
    shape: [usize; 4],
    mut options: ConvOptions<2>,
    transpose: bool,
) -> Result<Tensor> {
    options.layout = SpatialLayout::ChannelsFirst;
    product(grad, weight, None, options, !transpose, shape)
}

// Reversing a transposed product exchanges x and g in the weight VJP.
// The same ordinary cross-correlation coordinates then apply to both cases.
#[cfg(feature = "autograd")]
pub(crate) fn conv_weight_grad(
    grad: &Tensor,
    x: &Tensor,
    shape: [usize; 4],
    options: ConvOptions<2>,
    transpose: bool,
) -> Result<Tensor> {
    let (x, g) = if transpose { (grad, x) } else { (x, grad) };
    let per_output = shape[0] / options.groups;
    let [batch, _, oh, ow] = *g.dims() else {
        unreachable!("canonical gradient")
    };
    let [_, per_input, _, _] = shape;
    // All coordinate products were bounded by the checked forward geometry.
    let coordinate = |axis: usize, o: usize, k: usize| {
        (o * options.stride[axis] + k * options.dilation[axis])
            .checked_sub(options.padding[axis])
            .filter(|&i| i < x.dims()[axis + 2])
    };
    floats!(g, |T| image::<T, _>(x, |src| image::<T, _>(g, |seed| {
        write(
            g,
            shape,
            SpatialLayout::ChannelsFirst,
            |oc, local, ky, kx| {
                let ic = oc / per_output * per_input + local;
                let mut sum = 0.;
                for n in 0..batch {
                    for oy in 0..oh {
                        let Some(iy) = coordinate(0, oy, ky) else {
                            continue;
                        };
                        for ox in 0..ow {
                            if let Some(ix) = coordinate(1, ox, kx) {
                                sum += ReduceElement::to_f64(src.at(n, ic, iy, ix))
                                    * ReduceElement::to_f64(seed.at(n, oc, oy, ox));
                            }
                        }
                    }
                }
                <T as ReduceElement>::from_f64(sum)
            },
        )
    })))
}

pub(crate) fn fold(x: &Tensor, windows: &Layout, shape: &[usize]) -> Result<Tensor> {
    let mut output = Tensor::zeros(shape, x.dtype(), x.device())?
        .try_into_exclusive()
        .map_err(|_| Error::StorageAliasConflict { op: "fold" })?;
    let storage = output.storage.cpu_mut()?;
    x.with_cpu_storage_inner(|input, layout| {
        dispatch!(x, |T| {
            let values = T::cpu_storage_ref_as_slice(input)?;
            let dst = T::cpu_storage_as_mut_slice(storage)?;
            for (i, j) in layout.strided_index().zip(windows.strided_index()) {
                dst[j] = dst[j].add(values[i]);
            }
            Ok(())
        })
    })?;
    Ok(output.into_tensor())
}

pub(crate) fn fold_image(
    x: &Tensor,
    [h, w]: [usize; 2],
    [kh, kw]: [usize; 2],
    options: ConvOptions<2>,
) -> Result<Tensor> {
    if options.groups != 1 || options.output_padding != [0, 0] {
        return Err(invalid(
            "fold2d",
            "fold requires one group and zero output padding",
        ));
    }
    if h == 0 || w == 0 {
        return Err(invalid("fold2d", "output size must be positive"));
    }
    let [n, depth, locations] = *x.dims() else {
        unreachable!("canonical columns")
    };
    let oh = Axis::new(h, kh, options, 0).output(false, 0)?;
    let ow = Axis::new(w, kw, options, 1).output(false, 0)?;
    let area = kh.checked_mul(kw).ok_or(Error::ShapeElementCountOverflow)?;
    if !depth.is_multiple_of(area) || oh.checked_mul(ow) != Some(locations) {
        return Err(invalid(
            "fold2d",
            "columns must have C*KH*KW rows and one entry per window",
        ));
    }
    let c = depth / area;
    let rows = Axis::new(oh, kh, options, 0);
    let cols = Axis::new(ow, kw, options, 1);
    x.with_cpu_storage_inner(|storage, l| {
        let [sn, sc, sl] = *l.stride() else {
            unreachable!("canonical columns")
        };
        dispatch!(x, |T| {
            let values = T::cpu_storage_ref_as_slice(storage)?;
            write(
                x,
                [n, c, h, w],
                options.layout,
                |batch, channel, y, column| {
                    let mut sum = <T as ReduceElement>::zero();
                    for (ky, iy) in rows.taps(y, true) {
                        for (kx, ix) in cols.taps(column, true) {
                            let row = (channel * kh + ky) * kw + kx;
                            let index =
                                l.start_offset() + batch * sn + row * sc + (iy * ow + ix) * sl;
                            sum = sum.add(values[index]);
                        }
                    }
                    sum
                },
            )
        })
    })
}

/// Transpose of fold_image. The forward validated the window geometry and
/// column count. Invalid positions in a padded window receive exactly zero.
#[cfg(feature = "autograd")]
pub(crate) fn unfold_image(
    grad: &Tensor,
    [kh, kw]: [usize; 2],
    options: ConvOptions<2>,
) -> Result<Tensor> {
    let [n, c, h, w] = *grad.dims() else {
        unreachable!("canonical seed")
    };
    let oh = Axis::new(h, kh, options, 0).output(false, 0)?;
    let ow = Axis::new(w, kw, options, 1).output(false, 0)?;
    let shape = [n, c * kh * kw, oh * ow];
    let [sy, sx] = options.stride;
    let [dy, dx] = options.dilation;
    let [py, px] = options.padding;
    floats!(grad, |T| image::<T, _>(
        grad,
        |g| Tensor::from_exact_writer(shape, grad.device(), |out| {
            if n == 0 || c == 0 {
                return Ok(());
            }
            let zero = <T as ReduceElement>::zero();
            for b in 0..n {
                for ch in 0..c {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            for oy in 0..oh {
                                let Some(y) =
                                    (oy * sy + ky * dy).checked_sub(py).filter(|&y| y < h)
                                else {
                                    out.extend_repeated(zero, ow)?;
                                    continue;
                                };
                                out.extend_exact((0..ow).map(|ox| {
                                    match (ox * sx + kx * dx).checked_sub(px) {
                                        Some(x) if x < w => g.at(b, ch, y, x),
                                        _ => zero,
                                    }
                                }))?;
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    ))
}
