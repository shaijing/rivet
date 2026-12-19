use crate::tensor::batch::rules::*;
use crate::{ConvOptions, DType, Pool2dOptions, SpatialLayout};

rule!(Matmul, 2, (), |[x, y], ()| {
    if x.rank() != 3 || y.rank() != 3 {
        return Err(invalid("matmul expects two matrices per sample"));
    }
    x.broadcast_matmul(y)
});
rule!(BroadcastMatmul, 2, (), |[x, y], ()| {
    if x.rank() < 3 || y.rank() < 3 {
        return Err(invalid("broadcast_matmul expects matrix operands"));
    }
    let (x, y) = broadcast_pair(x, y)?;
    x.broadcast_matmul(&y)
});
rule!(Dot, 2, (), |[x, y], ()| {
    if x.rank() != 2 || x.dims() != y.dims() || x.dtype() != y.dtype() || !x.dtype().is_float() {
        return Err(invalid("dot expects equal length floating point vectors"));
    }
    // Match Dot's f64 multiplication and accumulation before rounding.
    let a = x.to_dtype(DType::F64)?.unsqueeze(1)?;
    let b = y.to_dtype(DType::F64)?.unsqueeze(2)?;
    a.broadcast_matmul(&b)?
        .squeeze(2)?
        .squeeze(1)?
        .to_dtype(x.dtype())
});
rule!(Mv, 2, (), |[x, y], ()| {
    if x.rank() != 3 || y.rank() != 2 {
        return Err(invalid("mv expects a matrix and a vector"));
    }
    x.broadcast_matmul(&y.unsqueeze(2)?)?.squeeze(2)
});

// Reuse the native N dimension, including when each sample already has one.
fn spatial(x: &Tensor, n: usize, f: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    if x.rank() == n + 2 {
        return f(x);
    }
    if x.rank() != n + 3 {
        return Err(invalid("unexpected spatial sample rank"));
    }
    let y = f(&x.flatten(0, 1)?)?;
    let mut shape = x.dims()[..2].to_vec();
    shape.extend_from_slice(&y.dims()[1..]);
    y.reshape(shape)
}

rule!(MaxPool2d, 1, Pool2dOptions, |[x], opts| spatial(
    x,
    2,
    |v| v.max_pool2d(opts)
));
rule!(AvgPool2d, 1, (Pool2dOptions, bool), |[x], (opts, pad)| {
    spatial(x, 2, |v| v.avg_pool2d(opts, pad))
});
type AdaptiveOptions = ([usize; 2], SpatialLayout);
rule!(AdaptiveMaxPool2d, 1, AdaptiveOptions, |[x], opts| {
    spatial(x, 2, |v| v.adaptive_max_pool2d(opts.0, opts.1))
});
rule!(AdaptiveAvgPool2d, 1, AdaptiveOptions, |[x], opts| {
    spatial(x, 2, |v| v.adaptive_avg_pool2d(opts.0, opts.1))
});

fn convolution<const N: usize>(
    (x, w, bias): (&Tensor, &Tensor, Option<&Tensor>),
    mut opts: ConvOptions<N>,
    run: impl Fn(&Tensor, &Tensor, Option<&Tensor>, ConvOptions<N>) -> Result<Tensor>,
) -> Result<Tensor> {
    if w.batch_dim().is_none() && bias.and_then(Tensor::batch_dim).is_none() {
        return aligned(&[x], None, |xs| {
            spatial(&xs[0], N, |v| run(v, w, bias, opts))
        });
    }
    if !matches!(x.rank().checked_sub(N), Some(1 | 2))
        || w.rank() != N + 2
        || bias.is_some_and(|b| b.rank() != 1)
    {
        return Err(invalid("unexpected convolution sample rank"));
    }
    if w.batch_dim().is_none()
        && let Some(bias) = bias
    {
        // A mapped bias alone does not require replicating the kernel.
        return aligned(&[x, bias], None, |xs| {
            let y = spatial(&xs[0], N, |v| run(v, w, None, opts))?;
            let ch = match opts.layout {
                SpatialLayout::ChannelsFirst => y.rank() - N - 1,
                SpatialLayout::ChannelsLast => y.rank() - 1,
            };
            if xs[1].dims()[1] != y.dims()[ch] {
                return Err(invalid("bias size must match the output channels"));
            }
            let mut shape = vec![1; y.rank()];
            shape[0] = y.dims()[0];
            shape[ch] = y.dims()[ch];
            y.broadcast_add(&xs[1].reshape(shape)?)
        });
    }
    let mut inputs = vec![x, w];
    inputs.extend(bias);
    aligned(&inputs, None, |xs| {
        let x = &xs[0];
        let batch = x.dims()[0];
        if batch == 0 {
            // Validate the original shapes without constructing a zero-group convolution.
            let sample = |t: &Tensor| Tensor::zeros(&t.dims()[1..], t.dtype(), t.device());
            let y = run(
                &sample(x)?,
                &sample(&xs[1])?,
                xs.get(2).map(sample).transpose()?.as_ref(),
                opts,
            )?;
            return y.unsqueeze(0)?.narrow(0, 0, 0);
        }
        // Adjacent groups consume adjacent channel blocks, also for transposed kernels.
        let ch = match opts.layout {
            SpatialLayout::ChannelsFirst => x.rank() - N - 2,
            SpatialLayout::ChannelsLast => x.rank() - 2,
        };
        opts.groups = opts.groups.checked_mul(batch).ok_or(Error::RangeOverflow)?;
        let x = move_axis(x, 0, ch)?.flatten(ch, ch + 1)?;
        let w = xs[1].flatten(0, 1)?;
        let bias = xs.get(2).map(Tensor::flatten_all).transpose()?;
        let y = run(&x, &w, bias.as_ref(), opts)?;
        let mut shape = y.dims().to_vec();
        shape[ch] /= batch;
        shape.insert(ch, batch);
        move_axis(&y.reshape(shape)?, ch, 0)
    })
}

macro_rules! conv {
    ($id:ident,$n:literal,$method:ident) => {
        impl BatchRule<(&Tensor, &Tensor, Option<&Tensor>), ConvOptions<$n>> for p::$id {
            fn apply_batch(
                self,
                inputs: (&Tensor, &Tensor, Option<&Tensor>),
                opts: ConvOptions<$n>,
            ) -> Result<Tensor> {
                convolution(inputs, opts, Tensor::$method)
            }
        }
    };
}
conv!(Conv1d, 1, conv1d);
conv!(Conv2d, 2, conv2d);
conv!(ConvTranspose1d, 1, conv_transpose1d);
conv!(ConvTranspose2d, 2, conv_transpose2d);

rule!(Outer, 2, (), |[x, y], ()| {
    if x.rank() != 2 || y.rank() != 2 || !matches!(x.dtype(), DType::F32 | DType::F64) {
        return Err(invalid("outer expects floating point vectors"));
    }
    x.unsqueeze(2)?.broadcast_mul(&y.unsqueeze(1)?)
});
rule!(Addmm, 3, (f64, f64), |[z, x, y], params| {
    if x.rank() != 3 || y.rank() != 3 {
        return Err(invalid("addmm expects matrix operands"));
    }
    bind(p::Baddbmm, [z, x, y], params)
});
rule!(Baddbmm, 3, (f64, f64), |[z, x, y], params| {
    if x.rank() < 3 || y.rank() < 3 {
        return Err(invalid("baddbmm expects matrix operands"));
    }
    let (x, y) = broadcast_pair(x, y)?;
    bind(p::Baddbmm, [z, &x, &y], params)
});
rule!(Addmv, 3, (f64, f64), |[z, x, y], (alpha, beta)| {
    if x.rank() != 3 || y.rank() != 2 {
        return Err(invalid("addmv expects a matrix and a vector"));
    }
    z.batch_addmv(x, y, alpha, beta, false)
});

fn matrix_vector(x: &Tensor, y: &Tensor) -> Result<(Tensor, Tensor)> {
    if x.rank() < 3 || y.rank() < 2 {
        return Err(invalid("expected matrix and vector operands"));
    }
    let rank = x.rank().max(y.rank() + 1);
    Ok((expand_rank(x, rank)?, expand_rank(y, rank - 1)?))
}
rule!(BatchMv, 2, bool, |[x, y], transpose| {
    let (x, y) = matrix_vector(x, y)?;
    x.batch_mv(&y, transpose)
});
rule!(BatchAddmv, 3, (f64, f64, bool), |[z, x, y], params| {
    let (x, y) = matrix_vector(x, y)?;
    bind(p::BatchAddmv, [z, &x, &y], params)
});
