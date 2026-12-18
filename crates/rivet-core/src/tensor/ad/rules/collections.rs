use super::*;
use crate::{Device, GridIndexing, PaddingSide};
use std::borrow::Borrow;

impl<T: Borrow<Tensor>> JvpRule<p::CopyManyTo, &[T], &Device> for Custom {
    fn apply(
        _: p::CopyManyTo,
        xs: &[T],
        device: &Device,
        _: TransformFrame,
    ) -> Result<Vec<Tensor>> {
        xs.iter().map(|x| x.borrow().copy_to(device)).collect()
    }
}
impl JvpRule<p::Meshgrid, &[&Tensor], GridIndexing> for Custom {
    fn apply(
        op: p::Meshgrid,
        xs: &[&Tensor],
        indexing: GridIndexing,
        frame: TransformFrame,
    ) -> Result<Vec<Tensor>> {
        let (inputs, ds): (Vec<_>, Vec<_>) = xs.iter().map(|x| x.split_ad(frame)).unzip();
        Context::with_parent(|| {
            let outputs = bind(op, inputs.as_slice(), indexing)?;
            let xy = indexing == GridIndexing::XY && xs.len() > 1;
            outputs
                .into_iter()
                .zip(ds)
                .enumerate()
                .map(|(i, (z, dx))| {
                    let axis = if xy && i < 2 { 1 - i } else { i };
                    let mut dims = vec![1; xs.len()];
                    dims[axis] = xs[i].dim(0)?;
                    let shape = Shape::from(dims);
                    let dz = dx
                        .map(Op::Reshape(xs[i].shape().clone(), shape.clone()))?
                        .map(Op::Broadcast(shape, z.shape().clone()))?;
                    z.lift_ad(frame, dz)
                })
                .collect()
        })
    }
}
impl JvpRule<p::Einsum, &[&Tensor], &str> for Custom {
    fn apply(
        op: p::Einsum,
        xs: &[&Tensor],
        equation: &str,
        frame: TransformFrame,
    ) -> Result<Tensor> {
        let (inputs, ds): (Vec<_>, Vec<_>) = xs.iter().map(|x| x.split_ad(frame)).unzip();
        Context::with_parent(|| {
            let z = bind(op, inputs.as_slice(), equation)?;
            let mut dz = Tangent::Zero;
            for (i, dx) in ds.into_iter().enumerate() {
                if matches!(dx, Tangent::Zero) {
                    continue;
                }
                let eq = equation.to_owned();
                let mut factors: Vec<_> = inputs.iter().copied().cloned().collect();
                factors.remove(i);
                let term = dx.through(inputs[i], move |d| {
                    let mut args: Vec<_> = factors.iter().collect();
                    args.insert(i, d);
                    Tensor::einsum(&eq, &args)
                })?;
                dz = dz.add(term)?;
            }
            z.lift_ad(frame, dz)
        })
    }
}
fn padded(xs: &[&Tensor], shape: &[usize], side: PaddingSide) -> Result<Tensor> {
    let rows = xs
        .iter()
        .map(|x| {
            let pads = shape
                .iter()
                .zip(x.dims())
                .enumerate()
                .map(|(i, (&n, &m))| {
                    if i == 0 && side == PaddingSide::Left {
                        (n - m, 0)
                    } else {
                        (0, n - m)
                    }
                })
                .collect::<Vec<_>>();
            x.pad(&pads, crate::PadMode::Zero)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::stack(&rows.iter().collect::<Vec<_>>(), 0)
}
impl<T: TensorElement> JvpRule<p::StackPadded, &[&Tensor], (&[usize], T)> for Custom {
    fn apply(
        op: p::StackPadded,
        xs: &[&Tensor],
        a: (&[usize], T),
        frame: TransformFrame,
    ) -> Result<Tensor> {
        let inputs: Vec<_> = xs.iter().map(|x| x.split_ad(frame).0).collect();
        let z = Context::with_parent(|| bind(op, inputs.as_slice(), a))?;
        z.lift_ad(
            frame,
            padded(xs, a.0, PaddingSide::Right)?.split_ad(frame).1,
        )
    }
}
impl<T: TensorElement> JvpRule<p::PadSequence, &[&Tensor], (T, PaddingSide)> for Custom {
    fn apply(
        op: p::PadSequence,
        xs: &[&Tensor],
        a: (T, PaddingSide),
        frame: TransformFrame,
    ) -> Result<(Tensor, Tensor)> {
        let inputs: Vec<_> = xs.iter().map(|x| x.split_ad(frame).0).collect();
        let (z, lens) = Context::with_parent(|| bind(op, inputs.as_slice(), a))?;
        let dz = padded(xs, &z.dims()[1..], a.1)?.split_ad(frame).1;
        Ok((z.lift_ad(frame, dz)?, lens))
    }
}
fn features(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    params: (&[usize], f64),
    center: bool,
) -> Result<Tensor> {
    let axes: Vec<_> = ((x.rank() - params.0.len()) as isize..x.rank() as isize).collect();
    let u = if center {
        x.broadcast_sub(&x.mean_dims(&axes, true)?)?
    } else {
        x.clone()
    };
    let inv = u
        .square()?
        .mean_dims(&axes, true)?
        .affine(1., params.1)?
        .rsqrt()?;
    let mut out = u.broadcast_mul(&inv)?;
    if let Some(w) = w {
        out = out.broadcast_mul(w)?
    }
    if let Some(b) = b {
        out = out.broadcast_add(b)?
    }
    Ok(out)
}
impl JvpRule<p::LayerNorm, (&Tensor, Option<&Tensor>, Option<&Tensor>), (&[usize], f64)>
    for Custom
{
    fn apply(
        op: p::LayerNorm,
        (x, w, b): (&Tensor, Option<&Tensor>, Option<&Tensor>),
        a: (&[usize], f64),
        f: TransformFrame,
    ) -> Result<Tensor> {
        let z = Context::with_parent(|| {
            bind(
                op,
                (
                    x.split_ad(f).0,
                    w.map(|t| t.split_ad(f).0),
                    b.map(|t| t.split_ad(f).0),
                ),
                a,
            )
        })?;
        z.lift_ad(f, features(x, w, b, a, true)?.split_ad(f).1)
    }
}
impl JvpRule<p::RmsNorm, (&Tensor, Option<&Tensor>), (&[usize], f64)> for Custom {
    fn apply(
        op: p::RmsNorm,
        (x, w): (&Tensor, Option<&Tensor>),
        a: (&[usize], f64),
        f: TransformFrame,
    ) -> Result<Tensor> {
        let z =
            Context::with_parent(|| bind(op, (x.split_ad(f).0, w.map(|t| t.split_ad(f).0)), a))?;
        z.lift_ad(f, features(x, w, None, a, false)?.split_ad(f).1)
    }
}
impl JvpRule<p::BinCount, (&Tensor, Option<&Tensor>), (usize, usize)> for Custom {
    fn apply(
        op: p::BinCount,
        (x, w): (&Tensor, Option<&Tensor>),
        a: (usize, usize),
        f: TransformFrame,
    ) -> Result<Tensor> {
        let x = x.split_ad(f).0.clone();
        Context::with_parent(|| {
            let z = bind(op, (&x, w.map(|t| t.split_ad(f).0)), a)?;
            let Some(w) = w else { return Ok(z) };
            let dz = w
                .split_ad(f)
                .1
                .through(w, move |d| x.bincount(a.0, Some(d), a.1))?;
            z.lift_ad(f, dz)
        })
    }
}
impl JvpRule<p::Histogram, (&Tensor, Option<&Tensor>), (usize, Option<(f64, f64)>)> for Custom {
    fn apply(
        op: p::Histogram,
        (x, w): (&Tensor, Option<&Tensor>),
        a: (usize, Option<(f64, f64)>),
        f: TransformFrame,
    ) -> Result<(Tensor, Tensor)> {
        let (x, dx) = x.split_ad(f);
        Context::with_parent(|| {
            let (z, edges) = bind(op, (x, w.map(|t| t.split_ad(f).0)), a)?;
            let mut dz = Tangent::Zero;
            if let Some(w) = w {
                let data = x.clone();
                dz = w
                    .split_ad(f)
                    .1
                    .through(w, move |d| Ok(data.histogram(a.0, a.1, Some(d))?.0))?;
            }
            let mut de = Tangent::Zero;
            if a.1.is_none() && x.elem_count() > 0 && !matches!(dx, Tangent::Zero) {
                // Auto-ranging ignores non-finite observations. If the finite
                // subset is empty the kernel uses a constant [0, 1] range.
                let mask = x.is_finite()?;
                let finite = x.mask_select(&mask)?;
                if finite.elem_count() == 0 {
                    return Ok((z.lift_ad(f, dz)?, edges));
                }
                let dx = dx.through(x, move |d| d.mask_select(&mask))?;
                let x = &finite;
                let hi = x.max_all()?;
                let lo = x.min_all()?;
                let t = Tensor::linspace(0f64, 1., a.0 + 1, true, x.device())?;
                let low = super::reductions::extreme(x, dx.clone(), &lo, &all_axes(x), false)?;
                let high = super::reductions::extreme(x, dx, &hi, &all_axes(x), false)?;
                let extend = |v: Tangent| {
                    v.map(Op::Cast(x.dtype(), DType::F64))?
                        .map(Op::Broadcast(lo.shape().clone(), edges.shape().clone()))
                };
                de = extend(low)?
                    .map(Op::Mul(t.affine(-1., 1.)?))?
                    .add(extend(high)?.map(Op::Mul(t))?)?;
            }
            Ok((z.lift_ad(f, dz)?, edges.lift_ad(f, de)?))
        })
    }
}

fn bases<'a>(xs: &[&'a Tensor], f: TransformFrame) -> Vec<&'a Tensor> {
    xs.iter().map(|x| jet::split(x, f).0).collect()
}

impl JetRule<p::Meshgrid, &[&Tensor], GridIndexing> for Recurrence {
    fn apply_jet(
        op: p::Meshgrid,
        xs: &[&Tensor],
        a: GridIndexing,
        f: TransformFrame,
        _: usize,
    ) -> Result<Vec<Tensor>> {
        let out = Context::with_parent(|| bind(op, bases(xs, f).as_slice(), a))?;
        let xy = a == GridIndexing::XY && xs.len() > 1;
        out.into_iter()
            .enumerate()
            .map(|(i, z)| {
                let axis = if xy && i < 2 { 1 - i } else { i };
                let mut dims = vec![1; xs.len()];
                dims[axis] = xs[i].dim(0)?;
                let expanded = xs[i].reshape(dims)?.broadcast_as(z.shape())?;
                jet::rebase(z, &expanded, f)
            })
            .collect()
    }
}
impl<T: TensorElement> JetRule<p::StackPadded, &[&Tensor], (&[usize], T)> for Recurrence {
    fn apply_jet(
        op: p::StackPadded,
        xs: &[&Tensor],
        a: (&[usize], T),
        f: TransformFrame,
        _: usize,
    ) -> Result<Tensor> {
        let z = Context::with_parent(|| bind(op, bases(xs, f).as_slice(), a))?;
        jet::rebase(z, &padded(xs, a.0, PaddingSide::Right)?, f)
    }
}
impl<T: TensorElement> JetRule<p::PadSequence, &[&Tensor], (T, PaddingSide)> for Recurrence {
    fn apply_jet(
        op: p::PadSequence,
        xs: &[&Tensor],
        a: (T, PaddingSide),
        f: TransformFrame,
        _: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (z, lens) = Context::with_parent(|| bind(op, bases(xs, f).as_slice(), a))?;
        let out = padded(xs, &z.dims()[1..], a.1)?;
        Ok((jet::rebase(z, &out, f)?, lens))
    }
}

impl JetRule<p::LayerNorm, (&Tensor, Option<&Tensor>, Option<&Tensor>), (&[usize], f64)>
    for Recurrence
{
    fn apply_jet(
        op: p::LayerNorm,
        (x, w, b): (&Tensor, Option<&Tensor>, Option<&Tensor>),
        a: (&[usize], f64),
        f: TransformFrame,
        _: usize,
    ) -> Result<Tensor> {
        let z = Context::with_parent(|| {
            bind(
                op,
                (
                    jet::split(x, f).0,
                    w.map(|t| jet::split(t, f).0),
                    b.map(|t| jet::split(t, f).0),
                ),
                a,
            )
        })?;
        jet::rebase(z, &features(x, w, b, a, true)?, f)
    }
}
impl JetRule<p::RmsNorm, (&Tensor, Option<&Tensor>), (&[usize], f64)> for Recurrence {
    fn apply_jet(
        op: p::RmsNorm,
        (x, w): (&Tensor, Option<&Tensor>),
        a: (&[usize], f64),
        f: TransformFrame,
        _: usize,
    ) -> Result<Tensor> {
        let z = Context::with_parent(|| {
            bind(op, (jet::split(x, f).0, w.map(|t| jet::split(t, f).0)), a)
        })?;
        jet::rebase(z, &features(x, w, None, a, false)?, f)
    }
}

fn weighted(
    z: Tensor,
    w: Option<&Tensor>,
    f: TransformFrame,
    apply: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let Some(w) = w else { return Ok(z) };
    match jet::split(w, f).1 {
        jet::TaylorSeries::Zero => Ok(z),
        jet::TaylorSeries::Dense(ts) => {
            jet::lift(z, ts.iter().map(apply).collect::<Result<_>>()?, f)
        }
    }
}
impl JetRule<p::BinCount, (&Tensor, Option<&Tensor>), (usize, usize)> for Recurrence {
    fn apply_jet(
        op: p::BinCount,
        (x, w): (&Tensor, Option<&Tensor>),
        a: (usize, usize),
        f: TransformFrame,
        _: usize,
    ) -> Result<Tensor> {
        Context::with_parent(|| {
            let data = jet::split(x, f).0;
            let z = bind(op, (data, w.map(|v| jet::split(v, f).0)), a)?;
            weighted(z, w, f, |d| data.bincount(a.0, Some(d), a.1))
        })
    }
}
impl JetRule<p::Histogram, (&Tensor, Option<&Tensor>), (usize, Option<(f64, f64)>)> for Recurrence {
    fn apply_jet(
        op: p::Histogram,
        (x, w): (&Tensor, Option<&Tensor>),
        a: (usize, Option<(f64, f64)>),
        f: TransformFrame,
        _: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (counts, edges) = Context::with_parent(|| {
            let data = jet::split(x, f).0;
            let (z, e) = bind(op, (data, w.map(|v| jet::split(v, f).0)), a)?;
            Ok::<_, crate::Error>((
                weighted(z, w, f, |d| Ok(data.histogram(a.0, a.1, Some(d))?.0))?,
                e,
            ))
        })?;
        if a.1.is_some() || x.trace_frame() != Some(f) {
            return Ok((counts, edges));
        }
        let finite = x.mask_select(&x.is_finite()?)?;
        if finite.elem_count() == 0 {
            return Ok((counts, edges));
        }
        let t = Tensor::linspace(0f64, 1., a.0 + 1, true, x.device())?;
        let lo = finite.min_all()?.to_dtype(DType::F64)?;
        let hi = finite.max_all()?.to_dtype(DType::F64)?;
        let curve = lo
            .broadcast_mul(&t.affine(-1., 1.)?)?
            .add(&hi.broadcast_mul(&t)?)?;
        Ok((counts, jet::rebase(edges, &curve, f)?))
    }
}
