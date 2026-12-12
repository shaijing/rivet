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

pub(crate) fn conv(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions<2>,
    transpose: bool,
) -> Result<Tensor> {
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
    let per_output = outputs / groups;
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

pub(crate) fn fold(x: &Tensor, windows: &Layout, shape: &[usize]) -> Result<Tensor> {
    let mut output = Tensor::zeros(shape, x.dtype(), x.device())?
        .try_into_exclusive()
        .map_err(|_| Error::StorageAliasConflict { op: "fold" })?;
    let crate::Storage::Cpu(storage) = &mut output.storage;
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
