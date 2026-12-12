use super::*;

pub(crate) fn pool_grad(
    grad: &Tensor,
    shape: [usize; 4],
    options: Option<Pool2dOptions>,
    include_pad: bool,
    maxima: Option<&Tensor>,
) -> Result<Tensor> {
    let [n, c, h, w] = shape;
    let [_, _, oh, ow] = *grad.dims() else {
        unreachable!("canonical gradient")
    };
    let mut result = Tensor::zeros(shape, grad.dtype(), grad.device())?
        .try_into_exclusive()
        .map_err(|_| Error::StorageAliasConflict {
            op: "pool_backward",
        })?;
    let crate::Storage::Cpu(storage) = &mut result.storage;
    let range = |axis: usize, i: usize| match options {
        Some(opts) => pool_range(shape[axis + 2], opts, axis, i),
        None => adaptive_range(shape[axis + 2], grad.dims()[axis + 2], i),
    };
    let rows = axis_table(grad, oh, |i| range(0, i))?;
    let cols = axis_table(grad, ow, |i| range(1, i))?;
    let divisor = options
        .filter(|_| include_pad)
        .map(|opts| opts.kernel_size[0] as f64 * opts.kernel_size[1] as f64);
    floats!(grad, |T| image::<T, _>(grad, |seed| {
        let dst = T::cpu_storage_as_mut_slice(storage)?;
        let mut accumulate = |values: Option<Image<'_, T>>| {
            for batch in 0..n {
                for channel in 0..c {
                    let base = (batch * c + channel) * h * w;
                    for (oy, ys) in rows.iter().enumerate() {
                        for (ox, xs) in cols.iter().enumerate() {
                            let g = seed.at(batch, channel, oy, ox);
                            if let Some(input) = values {
                                let best = winner(input, batch, channel, ys, xs);
                                let i = base + best.0 * w + best.1;
                                dst[i] = dst[i].add(g);
                            } else {
                                let count = divisor.unwrap_or(ys.len() as f64 * xs.len() as f64);
                                let value = <T as ReduceElement>::from_f64(g.to_f64() / count);
                                for y in ys.clone() {
                                    for x in xs.clone() {
                                        let i = base + y * w + x;
                                        dst[i] = dst[i].add(value);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        };
        match maxima {
            Some(x) => image::<T, _>(x, |input| accumulate(Some(input))),
            None => accumulate(None),
        }
    }))?;
    Ok(result.into_tensor())
}

fn winner<T: WithDType + ReduceElement>(
    input: Image<'_, T>,
    batch: usize,
    channel: usize,
    ys: &Range<usize>,
    xs: &Range<usize>,
) -> (usize, usize) {
    let mut best = (ys.start, xs.start);
    let mut max = input.at(batch, channel, best.0, best.1);
    for y in ys.clone() {
        for x in xs.clone() {
            let value = input.at(batch, channel, y, x);
            if value.is_nan() || value.greater(max) {
                max = value;
                best = (y, x);
            }
        }
    }
    best
}

// Apply the same fixed selection to a different tensor. Re-running max
// on the direction would pick unrelated positions, including at ties.
pub(crate) fn pool_selected(
    input: &Tensor,
    direction: &Tensor,
    output: [usize; 2],
    options: Option<Pool2dOptions>,
) -> Result<Tensor> {
    let range = |axis: usize, i: usize| match options {
        Some(opts) => pool_range(input.dims()[axis + 2], opts, axis, i),
        None => adaptive_range(input.dims()[axis + 2], output[axis], i),
    };
    let shape = [input.dims()[0], input.dims()[1], output[0], output[1]];
    floats!(input, |T| image::<T, _>(input, |reference| image::<T, _>(
        direction,
        |values| {
            write(input, shape, SpatialLayout::ChannelsFirst, |n, c, y, x| {
                let (i, j) = winner(reference, n, c, &range(0, y), &range(1, x));
                values.at(n, c, i, j)
            })
        }
    )))
}
