use crate::tensor::ad::rules::*;
use crate::{
    ConvOptions, GridPadding, GridSampleOptions, Pool2dOptions, ResizeMode, ResizeOptions,
    SpatialLayout, StftOptions,
};

macro_rules! linear {
    ($($id:ident: $params:ty;)+) => {$(
        rule!(Linear, $id(1,$params), |[x],[dx],a,z|
            dx.through(x, move |d|bind(p::$id,[d],a)));
    )+};
}
linear! {
    AvgPool2d: (Pool2dOptions,bool);
    AdaptiveAvgPool2d: ([usize;2],SpatialLayout);
    Interpolate1d: (usize,ResizeOptions);
    Interpolate2d: ([usize;2],ResizeOptions);
    Fold: (usize,usize,usize);
    Fold2d: ([usize;2],[usize;2],ConvOptions<2>);
}
macro_rules! convolution {
    ($id:ident,$n:literal) => {
        impl JvpRule<p::$id, (&Tensor, &Tensor, Option<&Tensor>), ConvOptions<$n>> for Custom {
            fn apply(
                op: p::$id,
                (input, weight, bias): (&Tensor, &Tensor, Option<&Tensor>),
                a: ConvOptions<$n>,
                frame: TransformFrame,
            ) -> Result<Tensor> {
                let (x, dx) = input.split_ad(frame);
                let (w, dw) = weight.split_ad(frame);
                Context::with_parent(|| {
                    let z = bind(op, (x, w, bias.map(|t| t.split_ad(frame).0)), a)?;
                    let (u, v) = (x.clone(), w.clone());
                    let mut dz = dx
                        .through(x, move |d| bind(op, (d, &v, None), a))?
                        .add(dw.through(w, move |d| bind(op, (&u, d, None), a))?)?;
                    if let Some(b) = bias {
                        let mut dims = vec![1; z.rank()];
                        let c = if a.layout == SpatialLayout::ChannelsFirst {
                            z.rank() - $n - 1
                        } else {
                            z.rank() - 1
                        };
                        dims[c] = z.dim(c)?;
                        let shape = Shape::from(dims);
                        let db = b
                            .split_ad(frame)
                            .1
                            .map(Op::Reshape(b.shape().clone(), shape.clone()))?
                            .map(Op::Broadcast(shape, z.shape().clone()))?;
                        dz = dz.add(db)?;
                    }
                    z.lift_ad(frame, dz)
                })
            }
        }
    };
}
convolution!(Conv1d, 1);
convolution!(Conv2d, 2);
convolution!(ConvTranspose1d, 1);
convolution!(ConvTranspose2d, 2);

impl JvpRule<p::Stft, (&Tensor, Option<&Tensor>), StftOptions> for Custom {
    fn apply(
        op: p::Stft,
        (input, win): (&Tensor, Option<&Tensor>),
        a: StftOptions,
        frame: TransformFrame,
    ) -> Result<Tensor> {
        let (x, dx) = input.split_ad(frame);
        Context::with_parent(|| {
            let w = win.map(|t| t.split_ad(frame).0);
            let z = bind(op, (x, w), a)?;
            let window = w.cloned();
            let mut dz = dx.through(x, move |d| d.stft(a, window.as_ref()))?;
            if let Some(t) = win {
                let u = x.clone();
                dz = dz.add(
                    t.split_ad(frame)
                        .1
                        .through(t, move |d| u.stft(a, Some(d)))?,
                )?;
            }
            z.lift_ad(frame, dz)
        })
    }
}

fn spatial_start(x: &Tensor, layout: SpatialLayout) -> usize {
    x.rank()
        - if layout == SpatialLayout::ChannelsFirst {
            2
        } else {
            3
        }
}
fn max_pool(
    x: &Tensor,
    layout: SpatialLayout,
    options: Option<Pool2dOptions>,
    size: [usize; 2],
) -> Result<Tensor> {
    let h = spatial_start(x, layout);
    let window = |axis: usize, i: usize| {
        let n = x.dims()[h + axis];
        if let Some(a) = options {
            let base = i * a.stride[axis];
            let start = base.saturating_sub(a.padding[axis]).min(n);
            let end = (base + a.kernel_size[axis])
                .saturating_sub(a.padding[axis])
                .min(n);
            (start, end - start)
        } else {
            let start = i * n / size[axis];
            (start, ((i + 1) * n).div_ceil(size[axis]) - start)
        }
    };
    let mut rows = Vec::new();
    for i in 0..size[0] {
        let (r, n) = window(0, i);
        let row = x.narrow(h, r, n)?;
        let mut cols = Vec::new();
        for j in 0..size[1] {
            let (c, m) = window(1, j);
            let patch = row.narrow(h + 1, c, m)?;
            let axes = [h as isize, (h + 1) as isize];
            cols.push(if n == 0 || m == 0 {
                patch.sum_dims(&axes, true)?
            } else {
                patch.max_dims(&axes, true)?
            });
        }
        rows.push(Tensor::cat(&cols.iter().collect::<Vec<_>>(), h + 1)?);
    }
    Tensor::cat(&rows.iter().collect::<Vec<_>>(), h)
}
impl JvpRule<p::MaxPool2d, [&Tensor; 1], Pool2dOptions> for Custom {
    fn apply(
        op: p::MaxPool2d,
        [x]: [&Tensor; 1],
        a: Pool2dOptions,
        f: TransformFrame,
    ) -> Result<Tensor> {
        let z = Context::with_parent(|| bind(op, [x.split_ad(f).0], a))?;
        if z.elem_count() == 0 {
            return Ok(z);
        }
        let h = spatial_start(x, a.layout);
        let out = max_pool(x, a.layout, Some(a), [z.dim(h)?, z.dim(h + 1)?])?;
        z.lift_ad(f, out.split_ad(f).1)
    }
}
formula!(
    AdaptiveMaxPool2d(1, ([usize; 2], SpatialLayout)),
    |[x], a| max_pool(x, a.1, None, a.0)
);

// Split a normalized coordinate into the two neighboring pixel centers
// and the interpolation weight. Only the weight varies inside the cell.
fn coordinate(t: &Tensor, n: usize, a: GridSampleOptions) -> Result<(Tensor, Tensor, Tensor)> {
    let t = if a.padding == GridPadding::Reflection {
        let shifted = t.affine(1., 1.)?;
        let phase = shifted.sub(&shifted.affine(0.25, 0.)?.floor()?.affine(4., 0.)?)?;
        phase.affine(1., -2.)?.abs()?.affine(-1., 1.)?
    } else {
        t.clone()
    };
    let last = n.saturating_sub(1) as f64;
    let scale = if a.align_corners {
        last / 2.
    } else {
        n as f64 / 2.
    };
    if scale == 0. {
        return Ok((t.zeros_like()?, t.zeros_like()?, t.zeros_like()?));
    }
    let mut pos = t.affine(scale, last / 2.)?;
    if a.padding != GridPadding::Zeros {
        let zero = pos.zeros_like()?;
        pos = pos.maximum(&zero)?.minimum(&zero.affine(0., last)?)?;
    }
    let left = pos.floor()?;
    let w = pos.sub(&left)?;
    let lo = left.affine(1. / scale, -last / (2. * scale))?;
    let hi = lo.affine(1., 1. / scale)?;
    Ok((lo, hi, w))
}
fn grid(x: &Tensor, g: &Tensor, mut a: GridSampleOptions) -> Result<Tensor> {
    let h = spatial_start(x, a.layout);
    let axis = g.rank() - 1;
    let (x0, x1, u) = coordinate(&g.get_on_dim(axis, 0)?, x.dim(h + 1)?, a)?;
    let (y0, y1, v) = coordinate(&g.get_on_dim(axis, 1)?, x.dim(h)?, a)?;
    a.mode = ResizeMode::Nearest;
    let sample = |px: &Tensor, py: &Tensor| x.grid_sample_2d(&Tensor::stack(&[px, py], axis)?, a);
    let channel = if a.layout == SpatialLayout::ChannelsFirst {
        h - 1
    } else {
        axis
    };
    let lerp = |l: Tensor, r: Tensor, w: &Tensor| {
        l.add(&r.sub(&l)?.broadcast_mul(&w.unsqueeze(channel)?)?)
    };
    let top = lerp(sample(&x0, &y0)?, sample(&x1, &y0)?, &u)?;
    let bottom = lerp(sample(&x0, &y1)?, sample(&x1, &y1)?, &u)?;
    lerp(top, bottom, &v)
}
impl JvpRule<p::GridSample2d, [&Tensor; 2], GridSampleOptions> for Custom {
    fn apply(
        op: p::GridSample2d,
        [input, coords]: [&Tensor; 2],
        a: GridSampleOptions,
        f: TransformFrame,
    ) -> Result<Tensor> {
        let (x, dx) = input.split_ad(f);
        let (g, dg) = coords.split_ad(f);
        let z = Context::with_parent(|| bind(op, [x, g], a))?;
        let dz = if a.mode == ResizeMode::Linear && !matches!(dg, Tangent::Zero) {
            // Vary the image and the coordinates together. Splitting off
            // the image here would drop cross terms of a Taylor series.
            grid(input, coords, a)?.split_ad(f).1
        } else {
            Context::with_parent(|| {
                let grid = g.clone();
                dx.through(x, move |d| d.grid_sample_2d(&grid, a))
            })?
        };
        z.lift_ad(f, dz)
    }
}

// The convolution is bilinear in (input, weight). Include the bias once,
// per degree, including degrees where only the bias varies.
macro_rules! conv_series {
    ($id:ident,$n:literal) => {
        impl JetRule<p::$id, (&Tensor, &Tensor, Option<&Tensor>), ConvOptions<$n>> for Recurrence {
            fn apply_jet(
                op: p::$id,
                (x, w, b): (&Tensor, &Tensor, Option<&Tensor>),
                a: ConvOptions<$n>,
                f: TransformFrame,
                k: usize,
            ) -> Result<Tensor> {
                Context::with_parent(|| {
                    let x = jet::Polynomial::read(x, f, k);
                    let w = jet::Polynomial::read(w, f, k);
                    let b = b.map(|v| jet::split(v, f));
                    let mut out =
                        jet::Polynomial::new(bind(op, (&x.base, &w.base, b.map(|v| v.0)), a)?, k);
                    let mut biases = b.map(|(_, s)| s.entries().clone()).unwrap_or_default();
                    for (i, u) in x.active() {
                        for (j, v) in w.active() {
                            if j > k - i {
                                break;
                            }
                            let n = i + j;
                            if n == 0 {
                                continue;
                            }
                            let bias = biases.remove(&n);
                            let t = bind(op, (u, v, bias.as_ref()), a)?;
                            if let Some(old) = out.terms.get_mut(&n) {
                                *old = old.add(&t)?
                            } else {
                                out.terms.insert(n, t);
                            }
                        }
                    }
                    for (n, db) in biases {
                        let rank = out.base.rank();
                        let c = if a.layout == SpatialLayout::ChannelsFirst {
                            rank - $n - 1
                        } else {
                            rank - 1
                        };
                        let mut dims = vec![1; rank];
                        dims[c] = out.base.dim(c)?;
                        out.terms
                            .insert(n, db.reshape(dims)?.broadcast_as(out.base.shape())?);
                    }
                    out.finish(f)
                })
            }
        }
    };
}
conv_series!(Conv1d, 1);
conv_series!(Conv2d, 2);
conv_series!(ConvTranspose1d, 1);
conv_series!(ConvTranspose2d, 2);

impl JetRule<p::Stft, (&Tensor, Option<&Tensor>), StftOptions> for Recurrence {
    fn apply_jet(
        _: p::Stft,
        (x, window): (&Tensor, Option<&Tensor>),
        a: StftOptions,
        f: TransformFrame,
        k: usize,
    ) -> Result<Tensor> {
        Context::with_parent(|| {
            if let Some(w) = window {
                jet::product(x, w, f, k, |v, h| v.stft(a, Some(h)))
            } else {
                let (base, terms) = jet::split(x, f);
                terms.map(base.stft(a, None)?, f, |v| v.stft(a, None))
            }
        })
    }
}
taylor!(MaxPool2d(1, Pool2dOptions), |[x], a, z, f, k| {
    if z.elem_count() == 0 {
        Ok(z.clone())
    } else {
        let h = spatial_start(x, a.layout);
        max_pool(x, a.layout, Some(a), [z.dim(h)?, z.dim(h + 1)?])
    }
});
taylor!(GridSample2d(2, GridSampleOptions), |[x, g], a, z, f, k| {
    if a.mode == ResizeMode::Linear && g.trace_frame() == Some(f) {
        grid(x, g, a)
    } else {
        Context::with_parent(|| {
            let coords = jet::split(g, f).0;
            jet::split(x, f)
                .1
                .map(z.clone(), f, |v| v.grid_sample_2d(coords, a))
        })
    }
});
