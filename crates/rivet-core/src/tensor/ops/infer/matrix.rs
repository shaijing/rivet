use crate::tensor::ops::infer::*;

pub(in crate::tensor::ops) fn matmul_shape(
    a: &[usize],
    b: &[usize],
    batched: bool,
) -> Result<Vec<usize>> {
    let ([left @ .., m, k], [right @ .., inner, n]) = (a, b) else {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.to_vec(),
            rhs: b.to_vec(),
        });
    };
    if k != inner || (!batched && (!left.is_empty() || !right.is_empty())) {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.to_vec(),
            rhs: b.to_vec(),
        });
    }
    let mut d = Shape::from(left)
        .broadcast_shape_binary_op(&Shape::from(right))?
        .into_dims();
    d.extend([*m, *n]);
    Ok(d)
}

pub(in crate::tensor::ops) fn matrix_shape(a: &[usize], b: &[usize]) -> Result<[usize; 2]> {
    match (a, b) {
        ([m, k], [inner, n]) if k == inner => Ok([*m, *n]),
        _ => Err(Error::MatmulShapeMismatch {
            lhs: a.to_vec(),
            rhs: b.to_vec(),
        }),
    }
}

// Reuse the corresponding functional operation's matrix rules. An in-place
// destination may never expand, including when a solve broadcasts its batches.
fn exact_destination(
    c: &Context,
    source: OpId,
    inputs: &[TensorSpec],
) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let expected = source.primitive().evaluate(inputs, c.p, c.check_backend)?;
    let shape = expected.tensors[0]
        .concrete()
        .ok_or_else(|| c.err("expected concrete matrix shape"))?;
    same_shape(c.x().dims(), shape.dims())?;
    Ok(vec![])
}

pub(crate) fn matrix_update(c: &Context, source: OpId) -> Result<Vec<InferredTensor>> {
    exact_destination(c, source, c.xs)
}

pub(crate) fn matrix_overwrite(c: &Context, source: OpId) -> Result<Vec<InferredTensor>> {
    exact_destination(c, source, &c.xs[1..])
}

pub(crate) fn solve_into(c: &Context, source: OpId) -> Result<Vec<InferredTensor>> {
    exact_destination(c, source, &[c.xs[1].clone(), c.xs[0].clone()])
}

pub(crate) fn matmul(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    c.like(&matrix_shape(c.x().dims(), c.xs[1].dims())?)
}

pub(crate) fn broadcast_matmul(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    c.like(&matmul_shape(c.x().dims(), c.xs[1].dims(), true)?)
}

pub(in crate::tensor::ops) fn outer_shape(a: &[usize], b: &[usize]) -> Result<[usize; 2]> {
    match (a, b) {
        ([m], [n]) => Ok([*m, *n]),
        _ => Err(Error::InvalidArgument {
            op: "outer",
            reason: "expected vectors",
        }),
    }
}

pub(in crate::tensor::ops) fn check_dot(a: &[usize], b: &[usize]) -> Result<()> {
    if a.len() != 1 || b.len() != 1 {
        return Err(Error::InvalidArgument {
            op: "dot",
            reason: "expected vectors",
        });
    }
    same_shape(a, b)
}

pub(crate) fn norm(c: &Context) -> Result<Vec<InferredTensor>> {
    c.like(&[])
}

pub(crate) fn dot(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    check_dot(c.x().dims(), c.xs[1].dims())?;
    c.like(&[])
}

pub(crate) fn outer(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    c.like(&outer_shape(c.x().dims(), c.xs[1].dims())?)
}

fn matrix_dims(c: &Context) -> Result<[usize; 2]> {
    c.uniform()?;
    c.x()
        .dims()
        .try_into()
        .map_err(|_| c.err("expected a matrix"))
}

pub(crate) fn gram(c: &Context) -> Result<Vec<InferredTensor>> {
    let dims = matrix_dims(c)?;
    c.like(&[dims[usize::from(c.p.transpose)]; 2])
}

pub(crate) fn matrix_copy(c: &Context) -> Result<Vec<InferredTensor>> {
    let mut dims = matrix_dims(c)?;
    if c.p.transpose {
        dims.reverse();
    }
    c.like(&dims)
}

fn matrix_vector(c: &Context, batched: bool) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let offset = c.xs.len() - 2;
    let ([left @ .., nr, nc], [right @ .., k]) = (c.xs[offset].dims(), c.xs[offset + 1].dims())
    else {
        return Err(c.err("expected matrix and vector"));
    };
    let (rows, cols) = if batched && c.p.transpose {
        (nc, nr)
    } else {
        (nr, nc)
    };
    c.require(
        cols == k && (batched || (left.is_empty() && right.is_empty())),
        "incompatible matrix and vector",
    )?;
    let mut out = Shape::from(left)
        .broadcast_shape_binary_op(&Shape::from(right))?
        .into_dims();
    out.push(*rows);
    if offset == 1 {
        same_shape(c.x().dims(), &out)?;
    }
    c.like(&out)
}

fn product_update(c: &Context, batched: bool, reduce_batch: bool) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let shape = matmul_shape(c.xs[1].dims(), c.xs[2].dims(), batched)?;
    let expected = if reduce_batch {
        &shape[shape.len() - 2..]
    } else {
        &shape[..]
    };
    same_shape(c.x().dims(), expected)?;
    c.like(expected)
}

fn rank_update(c: &Context, symmetric: bool) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let a = c.x().dims();
    c.require(
        a.len() == 2 && c.xs[1].dims() == [a[0]],
        "invalid rank update",
    )?;
    if symmetric {
        c.require(a[0] == a[1], "expected square matrix")?;
    }
    if let Some(y) = c.xs.get(2) {
        same_shape(y.dims(), &[a[1]])?;
    }
    c.like(a)
}

fn rank_k_update(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let b = c.xs[1].dims();
    c.require(b.len() == 2, "expected matrix")?;
    same_shape(c.x().dims(), &[b[usize::from(c.p.transpose)]; 2])?;
    if let Some(y) = c.xs.get(2) {
        same_shape(b, y.dims())?;
    }
    c.like(c.x().dims())
}

fn structured(c: &Context, batched: bool, vector: bool) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let b = c.xs[1].dims();
    let width = if vector { 1 } else { 2 };
    let [left @ .., m, n] = c.x().dims() else {
        return Err(c.err("expected a matrix"));
    };
    c.require(
        m == n && b.len() >= width,
        "invalid structured matrix operands",
    )?;
    let (right, tail) = b.split_at(b.len() - width);
    c.require(
        tail[usize::from(!vector && c.p.right_side)] == *n
            && (batched || (left.is_empty() && right.is_empty())),
        "incompatible right hand side",
    )?;
    let mut out = Shape::from(left)
        .broadcast_shape_binary_op(&Shape::from(right))?
        .into_dims();
    out.extend(tail);
    c.like(&out)
}

pub(crate) fn mv(c: &Context) -> Result<Vec<InferredTensor>> {
    matrix_vector(c, false)
}

pub(crate) fn addmv(c: &Context) -> Result<Vec<InferredTensor>> {
    matrix_vector(c, false)
}

pub(crate) fn batch_mv(c: &Context) -> Result<Vec<InferredTensor>> {
    matrix_vector(c, true)
}

pub(crate) fn batch_addmv(c: &Context) -> Result<Vec<InferredTensor>> {
    matrix_vector(c, true)
}

pub(crate) fn addmm(c: &Context) -> Result<Vec<InferredTensor>> {
    product_update(c, false, false)
}

pub(crate) fn addbmm(c: &Context) -> Result<Vec<InferredTensor>> {
    product_update(c, true, true)
}

pub(crate) fn baddbmm(c: &Context) -> Result<Vec<InferredTensor>> {
    product_update(c, true, false)
}

pub(crate) fn addr(c: &Context) -> Result<Vec<InferredTensor>> {
    rank_update(c, false)
}

pub(crate) fn symmetric_rank1_update(c: &Context) -> Result<Vec<InferredTensor>> {
    rank_update(c, true)
}

pub(crate) fn symmetric_rank2_update(c: &Context) -> Result<Vec<InferredTensor>> {
    rank_update(c, true)
}

pub(crate) fn gram_update(c: &Context) -> Result<Vec<InferredTensor>> {
    rank_k_update(c)
}

pub(crate) fn symmetric_rank2k_update(c: &Context) -> Result<Vec<InferredTensor>> {
    rank_k_update(c)
}

pub(crate) fn triangular_mv(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, false, true)
}

pub(crate) fn symmetric_mv(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, false, true)
}

pub(crate) fn triangular_matmul(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, false, false)
}

pub(crate) fn triangular_matmul_with_options(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, false, false)
}

pub(crate) fn symmetric_matmul(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, false, false)
}

pub(crate) fn symmetric_matmul_with_side(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, false, false)
}

pub(crate) fn triangular_solve(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, false, c.xs[1].dims().len() == 1 && !c.p.right_side)
}

pub(crate) fn triangular_solve_with_options(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, false, c.xs[1].dims().len() == 1 && !c.p.right_side)
}

pub(crate) fn batch_triangular_solve(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, true, false)
}

pub(crate) fn batch_triangular_solve_vector(c: &Context) -> Result<Vec<InferredTensor>> {
    structured(c, true, true)
}
