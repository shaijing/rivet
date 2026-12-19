use crate::tensor::batch::rules::*;

fn target(x: &Tensor, shape: Shape) -> Result<Vec<usize>> {
    let actual = shape.checked_elem_count()?;
    let expected = sample_numel(x)?;
    if actual != expected {
        return Err(Error::ShapeMismatch { expected, actual });
    }
    let mut dims = vec![x.dims()[0]];
    dims.extend_from_slice(shape.dims());
    Ok(dims)
}
macro_rules! reshape {
    ($id:ident,$infer:ident,$method:ident) => {
        impl<S: Into<Shape>> BatchRule<[&Tensor; 1], S> for p::$id {
            fn apply_batch(self, inputs: [&Tensor; 1], shape: S) -> Result<Tensor> {
                super::super::view(inputs[0], |x| x.$method(target(x, shape.into())?))
            }
        }
        rule!($infer, 1, &[i128], |[x], dims| {
            let shape = Shape::infer(dims, sample_numel(x)?)?;
            x.$method(target(x, shape)?)
        });
    };
}
reshape!(Reshape, ReshapeInfer, reshape);
reshape!(View, ViewInfer, view);

impl<S: Into<Shape>> BatchRule<[&Tensor; 1], S> for p::BroadcastLeft {
    fn apply_batch(self, [x]: [&Tensor; 1], shape: S) -> Result<Tensor> {
        let mut dims = shape.into().dims().to_vec();
        dims.extend_from_slice(x.dims());
        x.broadcast_as(dims)
    }
}

rule!(FlattenAll, 1, (), |[x], ()| x
    .reshape((x.dims()[0], sample_numel(x)?)));
rule!(Flatten, 1, (usize, usize), |[x], (a, b)| if x.rank() == 1 {
    x.unsqueeze(1)
} else {
    x.flatten(axis(x, a)?, axis(x, b)?)
});
rule!(FlattenFrom, 1, usize, |[x], d| if x.rank() == 1 {
    x.unsqueeze(1)
} else {
    x.flatten_from(axis(x, d)?)
});
rule!(FlattenTo, 1, usize, |[x], d| if x.rank() == 1 {
    x.unsqueeze(1)
} else {
    x.flatten(1, axis(x, d)?)
});
rule!(Squeeze, 1, usize, |[x], d| x.squeeze(axis(x, d)?));
rule!(SqueezeAll, 1, (), |[x], ()| x.squeeze_dims(
    &sample_axes(x)
        .into_iter()
        .filter(|&i| x.dims()[i as usize] == 1)
        .collect::<Vec<_>>()
));
rule!(SqueezeDims, 1, &[isize], |[x], ds| x
    .squeeze_dims(&axes(ds, x.rank() - 1)?));
rule!(UnsqueezeDims, 1, &[isize], |[x], ds| x
    .unsqueeze_dims(&axes(ds, x.rank() - 1 + ds.len())?));
rule!(Transpose, 1, (usize, usize), |[x], (a, b)| x
    .transpose(axis(x, a)?, axis(x, b)?));
rule!(SwapDims, 1, (usize, usize), |[x], (a, b)| x
    .swap_dims(axis(x, a)?, axis(x, b)?));
rule!(T, 1, (), |[x], ()| {
    if x.rank() < 3 {
        return Err(invalid("t requires at least two sample axes"));
    }
    x.t()
});
rule!(MoveDim, 1, (isize, isize), |[x], (a, b)| {
    let ds = axes(&[a, b], x.rank() - 1)?;
    x.movedim(ds[0], ds[1])
});
rule!(MoveDims, 1, (&[isize], &[isize]), |[x], (a, b)| x
    .movedims(&axes(a, x.rank() - 1)?, &axes(b, x.rank() - 1)?));
rule!(Get, 1, usize, |[x], i| x.get_on_dim(1, i));
rule!(GetOnDim, 1, (usize, usize), |[x], (d, i)| x
    .get_on_dim(axis(x, d)?, i));
rule!(Narrow, 1, (usize, usize, usize), |[x], (d, i, n)| x.narrow(
    axis(x, d)?,
    i,
    n
));
rule!(Unfold, 1, (usize, usize, usize), |[x], (d, n, s)| x.unfold(
    axis(x, d)?,
    n,
    s
));
rule!(Flip, 1, &[usize], |[x], ds| {
    let dims = ds.iter().map(|&d| axis(x, d)).collect::<Result<Vec<_>>>()?;
    x.flip(&dims)
});
rule!(PadWithZeros, 1, (usize, usize, usize), |[x], (d, a, b)| x
    .pad_with_zeros(axis(x, d)?, a, b));
rule!(PadWithSame, 1, (usize, usize, usize), |[x], (d, a, b)| x
    .pad_with_same(axis(x, d)?, a, b));
rule!(Pad, 1, (&[(usize, usize)], PadMode), |[x], (pads, mode)| {
    if pads.len() >= x.rank() {
        return Err(invalid("padding exceeds sample rank"));
    }
    x.pad(pads, mode)
});
rule!(PadConstant<T>, 1, (&[(usize, usize)], T), |[x],
                                                  (
    pads,
    value,
)| {
    if pads.len() >= x.rank() {
        return Err(invalid("padding exceeds sample rank"));
    }
    x.pad_constant(pads, value)
});

macro_rules! join {
    ($id:ident,$method:ident) => {
        impl BatchRule<&[&Tensor], usize> for p::$id {
            fn apply_batch(self, inputs: &[&Tensor], dim: usize) -> Result<Tensor> {
                aligned(inputs, None, |xs| {
                    Tensor::$method(
                        &xs.iter().collect::<Vec<_>>(),
                        dim.checked_add(1).ok_or(Error::RangeOverflow)?,
                    )
                })
            }
        }
    };
}
join!(Cat, cat);
join!(Stack, stack);
