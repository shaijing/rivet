use super::*;

pub(super) fn extreme(
    x: &Tensor,
    dx: Tangent,
    z: &Tensor,
    axes: &[isize],
    keep: bool,
) -> Result<Tangent> {
    let mut shape = x.dims().to_vec();
    for i in x.normalize_axes(axes)? {
        shape[i] = 1
    }
    let mask = x.eq(&z.reshape(shape)?.broadcast_as(x.shape())?)?;
    let count = mask.to_dtype(x.dtype())?.sum_dims(axes, keep)?;
    let chosen = dx.map(Op::Select { mask, left: true })?;
    reduce(x, chosen, axes, keep, false)?.map(Op::Div(count))
}

// Each entry is the product of all other entries in its row. Pairing
// halves keeps the total work linear and the tree depth logarithmic.
// The polynomial remains differentiable even with several zero factors.
fn exclusive_products(rows: &Tensor) -> Result<Tensor> {
    let n = rows.dim(1)?;
    if n <= 1 {
        return rows.ones_like();
    }
    let k = n.div_ceil(2);
    let left = rows.narrow(1, 0, k)?;
    let right = rows.narrow(1, k, n - k)?;
    let right = if n % 2 == 1 {
        let unit = Tensor::ones((rows.dim(0)?, 1), rows.dtype(), rows.device())?;
        Tensor::cat(&[&right, &unit], 1)?
    } else {
        right
    };
    let rest = exclusive_products(&left.mul(&right)?)?;
    Tensor::cat(
        &[&right.mul(&rest)?, &left.mul(&rest)?.narrow(1, 0, n - k)?],
        1,
    )
}

fn product(x: &Tensor, dx: Tangent, _: &Tensor, axes: &[isize], keep: bool) -> Result<Tangent> {
    if x.elem_count() == 0 {
        return Ok(Tangent::Zero);
    }
    let reduced = x.normalize_axes(axes)?;
    let width = reduced.iter().map(|&i| x.dims()[i]).product::<usize>();
    if width == 1 {
        return reduce(x, dx, axes, keep, false);
    }
    let order: Vec<_> = (0..x.rank())
        .filter(|i| !reduced.contains(i))
        .chain(reduced.iter().copied())
        .collect();
    let mut inverse = vec![0; order.len()];
    for (i, &axis) in order.iter().enumerate() {
        inverse[axis] = i;
    }
    let grouped = x.permute(&order)?;
    let coeff = exclusive_products(&grouped.reshape((x.elem_count() / width, width))?)?
        .reshape(grouped.shape())?
        .permute(&inverse)?;
    reduce(x, dx.map(Op::Mul(coeff))?, axes, keep, false)
}
macro_rules! reduction_rule {
    (Linear, $($rule:tt)*) => { local_rule!($($rule)*); };
    (Recurrence, $($rule:tt)*) => { rule!(Custom, $($rule)*); };
}
macro_rules! reduction {
    ($strategy:ident,$fun:ident,$one:ident,$all:ident,$keep:ident,$dims:ident) => {
        reduction_rule!($strategy, $one(1, usize), |[x], [dx], a, z| $fun(
            x,
            dx,
            &z,
            &[a as isize],
            false
        ));
        reduction_rule!($strategy, $all(1, ()), |[x], [dx], a, z| $fun(
            x,
            dx,
            &z,
            &all_axes(x),
            false
        ));
        reduction_rule!($strategy, $keep(1, usize), |[x], [dx], a, z| $fun(
            x,
            dx,
            &z,
            &[a as isize],
            true
        ));
        reduction_rule!($strategy, $dims(1, (&[isize], bool)), |[x], [dx], a, z| {
            $fun(x, dx, &z, a.0, a.1)
        });
    };
}
reduction!(Linear, extreme, Min, MinAll, MinKeepdim, MinDims);
reduction!(Linear, extreme, Max, MaxAll, MaxKeepdim, MaxDims);
reduction!(Recurrence, product, Prod, ProdAll, ProdKeepdim, ProdDims);
local_rule!(NanMin(1, (usize, bool)), |[x], [dx], a, z| extreme(
    x,
    dx,
    &z,
    &[a.0 as isize],
    a.1
));
local_rule!(NanMax(1, (usize, bool)), |[x], [dx], a, z| extreme(
    x,
    dx,
    &z,
    &[a.0 as isize],
    a.1
));
local_rule!(NanSum(1, (usize, bool)), |[x], [dx], a, z| reduce(
    x,
    dx.map(Op::Select {
        mask: x.is_nan()?,
        left: false
    })?,
    &[a.0 as isize],
    a.1,
    false
));
local_rule!(NanMean(1, (usize, bool)), |[x], [dx], a, z| {
    let mask = x.is_nan()?;
    let valid = mask.where_cond(&x.zeros_like()?, &x.ones_like()?)?;
    let count = valid.sum_dims(&[a.0 as isize], a.1)?;
    reduce(
        x,
        dx.map(Op::Select { mask, left: false })?,
        &[a.0 as isize],
        a.1,
        false,
    )?
    .map(Op::Div(count))
});
fn stddev(
    x: &Tensor,
    dx: Tangent,
    z: &Tensor,
    axes: &[isize],
    keep: bool,
    c: usize,
) -> Result<Tangent> {
    let mask = z.eq(&z.zeros_like()?)?;
    let scale = mask.where_cond(&z.zeros_like()?, &z.recip()?.affine(0.5, 0.)?)?;
    variance(x, dx, axes, keep, c)?.map(Op::Mul(scale))
}
rule!(Custom, Std(1, usize), |[x], [dx], a, z| stddev(
    x,
    dx,
    &z,
    &[a as isize],
    false,
    1
));
rule!(Custom, StdKeepdim(1, usize), |[x], [dx], a, z| stddev(
    x,
    dx,
    &z,
    &[a as isize],
    true,
    1
));
rule!(
    Custom,
    StdDims(1, (&[isize], bool, usize)),
    |[x], [dx], a, z| stddev(x, dx, &z, a.0, a.1, a.2)
);
rule!(
    Custom,
    StdWithCorrection(1, (usize, usize)),
    |[x], [dx], a, z| stddev(x, dx, &z, &[a.0 as isize], false, a.1)
);
rule!(
    Custom,
    VarWithCorrection(1, (usize, usize)),
    |[x], [dx], a, z| variance(x, dx, &[a.0 as isize], false, a.1)
);
macro_rules! std_mean {
    ($id:ident,$ty:ty,|$a:ident| $args:expr) => {
        impl JvpRule<p::$id, [&Tensor; 1], $ty> for Custom {
            fn apply(
                op: p::$id,
                [input]: [&Tensor; 1],
                $a: $ty,
                frame: TransformFrame,
            ) -> Result<(Tensor, Tensor)> {
                let (x, dx) = input.split_ad(frame);
                Context::with_parent(|| {
                    let (v, m) = bind(op, [x], $a)?;
                    let (axes, keep, c) = $args;
                    let dv = stddev(x, dx.clone(), &v, axes, keep, c)?;
                    let dm = reduce(x, dx, axes, keep, true)?;
                    Ok((v.lift_ad(frame, dv)?, m.lift_ad(frame, dm)?))
                })
            }
        }
    };
}
std_mean!(StdMean, usize, |a| (&[a as isize], false, 1));
std_mean!(StdMeanDims, (&[isize], bool, usize), |a| a);

formula!(Cumprod(1, usize), |[x], a| {
    if x.dim(a)? == 0 {
        Ok(x.clone())
    } else {
        let mut prefix = x.narrow(a, 0, 1)?;
        let mut pieces = vec![prefix.clone()];
        for i in 1..x.dim(a)? {
            prefix = prefix.mul(&x.narrow(a, i, 1)?)?;
            pieces.push(prefix.clone());
        }
        Tensor::cat(&pieces.iter().collect::<Vec<_>>(), a)
    }
});
fn gather(x: &Tensor, dx: Tangent, indices: &Tensor, dim: usize) -> Result<Tangent> {
    let squeezed = indices.rank() != x.rank();
    let idx = if squeezed {
        indices.unsqueeze(dim)?
    } else {
        indices.clone()
    };
    let mut result = dx.map(Op::Index {
        shape: x.shape().clone(),
        indices: idx.clone(),
        axis: dim,
        gather: true,
    })?;
    if squeezed {
        result = result.map(Op::Reshape(idx.shape().clone(), indices.shape().clone()))?;
    }
    Ok(result)
}
macro_rules! indexed {
    ($id:ident,$ty:ty,|$a:ident| $dim:expr) => {
        impl JetRule<p::$id, [&Tensor; 1], $ty> for Linear {
            fn apply_jet(
                op: p::$id,
                [input]: [&Tensor; 1],
                $a: $ty,
                f: TransformFrame,
                k: usize,
            ) -> Result<(Tensor, Tensor)> {
                Context::with_parent(|| {
                    let x = jet::values(input, f, k)?;
                    let (z, idx) = bind(op, [&x[0]], $a)?;
                    let axis = $dim;
                    let flat = idx.rank() != input.rank();
                    let i = if flat {
                        idx.unsqueeze(axis)?
                    } else {
                        idx.clone()
                    };
                    let ds = x[1..]
                        .iter()
                        .map(|d| d.gather(&i, axis)?.reshape(idx.shape()))
                        .collect::<Result<_>>()?;
                    Ok((jet::lift(z, ds, f)?, idx))
                })
            }
        }
        impl JvpRule<p::$id, [&Tensor; 1], $ty> for Custom {
            fn apply(
                op: p::$id,
                [input]: [&Tensor; 1],
                $a: $ty,
                frame: TransformFrame,
            ) -> Result<(Tensor, Tensor)> {
                let (x, dx) = input.split_ad(frame);
                Context::with_parent(|| {
                    let (z, i) = bind(op, [x], $a)?;
                    let dz = gather(x, dx, &i, $dim)?;
                    Ok((z.lift_ad(frame, dz)?, i))
                })
            }
        }
    };
}
indexed!(Cummin, usize, |a| a);
indexed!(Cummax, usize, |a| a);
indexed!(MinWithIndices, (usize, bool), |a| a.0);
indexed!(MaxWithIndices, (usize, bool), |a| a.0);
indexed!(MedianWithIndices, (usize, bool), |a| a.0);
indexed!(SortWithIndices, (usize, bool), |a| a.0);
indexed!(TopKWithIndices, (usize, usize, bool, bool), |a| a.1);
local_rule!(Sort(1, (usize, bool)), |[x], [dx], a, z| gather(
    x,
    dx,
    &x.argsort(a.0, a.1)?,
    a.0
));
local_rule!(TopK(1, (usize, usize, bool, bool)), |[x], [dx], a, z| {
    gather(x, dx, &x.argtopk(a.0, a.1, a.2, a.3)?, a.1)
});
local_rule!(Median(1, (usize, bool)), |[x], [dx], a, z| gather(
    x,
    dx,
    &x.median_with_indices(a.0, a.1)?.1,
    a.0
));
fn quantile(x: &Tensor, q: f64, dim: usize, keep: bool) -> Result<Tensor> {
    let sorted = x.sort(dim, false)?.to_dtype(DType::F64)?;
    let rank = q * x.dim(dim)?.saturating_sub(1) as f64;
    let lo = sorted.narrow(dim, rank.floor() as usize, 1)?;
    let hi = sorted.narrow(dim, rank.ceil() as usize, 1)?;
    let z = lo
        .affine(1. - rank.fract(), 0.)?
        .add(&hi.affine(rank.fract(), 0.)?)?;
    if keep { Ok(z) } else { z.squeeze(dim) }
}
formula!(Quantile(1, (f64, usize, bool)), |[x], a| quantile(
    x, a.0, a.1, a.2
));
formula!(Percentile(1, (f64, usize, bool)), |[x], a| quantile(
    x,
    a.0 / 100.,
    a.1,
    a.2
));
macro_rules! masked {
    ($id:ident) => {
        local_rule!($id(2,(Option<&[isize]>,bool)), |[x,m],[dx,_dm],a,z|{
            let mask=m.clone();
            let dims=a.0.map(<[_]>::to_vec);
            dx.through(x,move |d|bind(p::$id,[d,&mask],(dims.as_deref(),a.1)))
        });
    };
}
masked!(MaskedSum);
masked!(MaskedMean);
