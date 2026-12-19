use super::*;

fn slice(indices: &[TensorIndex]) -> Vec<TensorIndex> {
    let mut out = vec![TensorIndex::Slice {
        start: None,
        stop: None,
        step: 1,
    }];
    out.extend_from_slice(indices);
    out
}

rule!(Slice, 1, &[TensorIndex], |[x], idx| x.slice(&slice(idx)));
rule!(SliceFill<T>, 1, (&[TensorIndex], T), |[x], (idx, v)| x
    .slice_fill(&slice(idx), v));
rule!(SliceAssign, 2, &[TensorIndex], |[x, src], idx| {
    let idx = slice(idx);
    let layout = crate::Layout::contiguous(x.shape())
        .as_ref()
        .slice_plan(&idx)?
        .0;
    x.slice_assign(&idx, &expand_rank(src, layout.dims().len())?)
});
rule!(SliceScatter, 2, (usize, usize), |[x, src], (d, start)| x
    .slice_scatter(src, axis(x, d)?, start));
rule!(SliceScatter0, 2, usize, |[x, src], start| x
    .slice_scatter(src, 1, start));

rule!(DynamicSlice, 2, &[usize], |[x, starts], sizes| x
    .batch_dynamic_slice(starts, sizes));
// A nested vmap has two independent leading axes. Flatten only those
// axes for the batching dimensions of stablehlo.gather.
rule!(BatchDynamicSlice, 2, &[usize], |[x, starts], sizes| {
    if x.rank() < 3 || starts.rank() != 3 || starts.dims()[1] != x.dims()[1] {
        return Err(invalid(
            "incompatible nested dynamic slice batch dimensions",
        ));
    }
    let y = x
        .flatten(0, 1)?
        .batch_dynamic_slice(&starts.flatten(0, 1)?, sizes)?;
    let mut shape = x.dims()[..2].to_vec();
    shape.extend_from_slice(&y.dims()[1..]);
    y.reshape(shape)
});

rule!(Gather, 2, usize, |[x, i], d| x.gather(i, axis(x, d)?));
rule!(Scatter, 3, usize, |[x, i, v], d| x.scatter(
    i,
    v,
    axis(x, d)?
));
rule!(ScatterAdd, 3, usize, |[x, i, v], d| x.scatter_add(
    i,
    v,
    axis(x, d)?
));

fn axis_indices(x: &Tensor, i: &Tensor, dim: usize) -> Result<Tensor> {
    if i.rank() != 2 {
        return Err(invalid("expected one index vector per sample"));
    }
    let mut shape = vec![1; x.rank()];
    shape[0] = i.dims()[0];
    shape[dim] = i.dims()[1];
    let mut target = x.dims().to_vec();
    target[dim] = i.dims()[1];
    i.reshape(shape)?.broadcast_as(target)
}

rule!(IndexSelect, 2, usize, |[x, i], d| {
    let dim = axis(x, d)?;
    x.gather(&axis_indices(x, i, dim)?, dim)
});
rule!(Embedding, 2, (), |[x, i], ()| {
    if x.rank() != 3 {
        return Err(invalid("expected an embedding matrix per sample"));
    }
    x.gather(&axis_indices(x, i, 1)?, 1)
});
rule!(Take, 2, usize, |[x, i], d| {
    let dim = axis(x, d)?;
    let mut shape = x.dims().to_vec();
    shape.splice(dim..=dim, i.dims()[1..].iter().copied());
    let n = Shape::from(&i.dims()[1..]).checked_elem_count()?;
    let indices = axis_indices(x, &i.reshape((i.dims()[0], n))?, dim)?;
    x.gather(&indices, dim)?.reshape(shape)
});
rule!(IndexAdd, 3, usize, |[x, i, v], d| {
    let dim = axis(x, d)?;
    x.scatter_add(&axis_indices(x, i, dim)?, v, dim)
});
rule!(SelectAssign, 3, usize, |[x, i, v], d| {
    let dim = axis(x, d)?;
    let indices = axis_indices(x, i, dim)?;
    let src = expand_rank(v, x.rank())?.broadcast_as(indices.shape())?;
    x.scatter(&indices, &src, dim)
});

rule!(GatherNd, 2, (), |[x, i], ()| {
    validate_nd(x, i)?;
    x.gather_nd(&i.batch_coordinates()?)
});
rule!(ScatterNd, 3, bool, |[x, i, v], add| {
    let depth = validate_nd(x, i)?;
    let rank = i.rank() - 1 + x.rank() - 1 - depth;
    x.scatter_nd(&i.batch_coordinates()?, &expand_rank(v, rank)?, add)
});
fn validate_nd(x: &Tensor, i: &Tensor) -> Result<usize> {
    if i.rank() < 2 || !i.dtype().is_int() {
        return Err(invalid("expected integer coordinate tuples per sample"));
    }
    let depth = i.dims()[i.rank() - 1];
    if depth >= x.rank() {
        return Err(invalid("too many coordinates per sample"));
    }
    Ok(depth)
}
