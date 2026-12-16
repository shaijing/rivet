use super::extensions::broadcast_matrix_inputs;
use super::*;
use crate::backend::native::kernels::linalg::extensions::ExtendedFloat;

fn vector_shape(matrix: &[usize], side: MatrixSide) -> Shape {
    let mut dims = matrix.to_vec();
    let axis = dims.len() - if side == MatrixSide::Left { 1 } else { 2 };
    dims.remove(axis);
    dims.into()
}

fn prepare_mv(a: &Tensor, x: &Tensor, transpose: bool) -> Result<(Tensor, Tensor, Shape)> {
    if a.rank() < 2 || x.rank() < 1 {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.dims().to_vec(),
            rhs: x.dims().to_vec(),
        });
    }
    let a = if transpose {
        a.transpose(a.rank() - 2, a.rank() - 1)?
    } else {
        a.clone()
    };
    let x = x.unsqueeze(x.rank())?;
    let (a, x) = broadcast_matrix_inputs(&a, &x)?;
    let rank = a.rank();
    let mut dims = a.dims()[..rank - 2].to_vec();
    dims.extend_from_slice(&[a.dims()[rank - 2], 1]);
    Ok((a, x, dims.into()))
}

pub(in crate::tensor) fn mv<T: ExtendedFloat>(
    a: &Tensor,
    x: &Tensor,
    seed: Option<&Tensor>,
    transpose: bool,
    alpha: f64,
    beta: f64,
) -> Result<Tensor> {
    let (a, x, matrix_shape) = prepare_mv(a, x, transpose)?;
    let shape = vector_shape(matrix_shape.dims(), MatrixSide::Left);
    if let Some(seed) = seed
        && seed.shape() != &shape
    {
        return Err(Error::ShapeMismatchBinary {
            lhs: seed.dims().to_vec(),
            rhs: shape.dims().to_vec(),
        });
    }
    let seed = seed.map(|seed| seed.unsqueeze(seed.rank())).transpose()?;
    let add = seed.as_ref().map(|seed| input::<T>(seed)).transpose()?;
    finish(
        linalg::batched_fused(input::<T>(&a)?, input::<T>(&x)?, add, alpha, beta, false)?,
        shape,
    )
}

pub(in crate::tensor) fn mv_into<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    x: &Tensor,
    alpha: f64,
    beta: f64,
    transpose: bool,
) -> Result<()> {
    let (a, x, matrix_shape) = prepare_mv(a, x, transpose)?;
    let shape = vector_shape(matrix_shape.dims(), MatrixSide::Left);
    if t.layout.shape() != &shape {
        return Err(Error::ShapeMismatchBinary {
            lhs: t.layout.dims().to_vec(),
            rhs: shape.dims().to_vec(),
        });
    }
    let a = input::<T>(&a)?;
    let x = input::<T>(&x)?;
    linalg::batched_into(
        mutable_values::<T>(t, "batch_addmv")?,
        matrix_shape.dims(),
        a,
        x,
        alpha,
        beta,
        false,
    )
}

fn matrix_rhs(rhs: &Tensor, side: MatrixSide, vector: bool) -> Result<Tensor> {
    let minimum_rank = if vector { 1 } else { 2 };
    if rhs.rank() < minimum_rank {
        return Err(Error::InvalidRank {
            expected: minimum_rank,
            actual: rhs.rank(),
        });
    }
    if vector {
        rhs.unsqueeze(rhs.rank() - usize::from(side == MatrixSide::Right))
    } else {
        Ok(rhs.clone())
    }
}

pub(in crate::tensor) fn solve_result<T: ExtendedFloat>(
    a: &Tensor,
    rhs: &Tensor,
    options: TriangularOptions,
    vector: bool,
) -> Result<Tensor> {
    let rhs = matrix_rhs(rhs, options.side, vector)?;
    let (a, rhs) = broadcast_matrix_inputs(a, &rhs)?;
    let shape = if vector {
        vector_shape(rhs.dims(), options.side)
    } else {
        rhs.shape().clone()
    };
    finish(
        linalg::triangular_batch(input::<T>(&a)?, input::<T>(&rhs)?, options)?,
        shape,
    )
}

pub(in crate::tensor) fn solve_owned<T: ExtendedFloat>(
    t: &mut ExclusiveTensor,
    a: &Tensor,
    options: TriangularOptions,
    vector: bool,
) -> Result<()> {
    let minimum_rank = if vector { 1 } else { 2 };
    if t.layout.dims().len() < minimum_rank || a.rank() < 2 {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.dims().to_vec(),
            rhs: t.layout.dims().to_vec(),
        });
    }
    let mut dims = t.layout.dims().to_vec();
    if vector {
        let axis = dims.len() - usize::from(options.side == MatrixSide::Right);
        dims.insert(axis, 1);
    }
    let rank = dims.len();
    let batch = Shape::from(a.dims()[..a.rank() - 2].to_vec())
        .broadcast_shape_binary_op(&Shape::from(dims[..rank - 2].to_vec()))?;
    if batch.dims() != &dims[..rank - 2] {
        let mut expanded = batch.dims().to_vec();
        expanded.extend_from_slice(&dims[rank - 2..]);
        let shape = if vector {
            vector_shape(&expanded, options.side)
        } else {
            expanded.into()
        };
        return Err(Error::ShapeMismatchBinary {
            lhs: t.layout.dims().to_vec(),
            rhs: shape.dims().to_vec(),
        });
    }
    let mut ashape = batch.dims().to_vec();
    ashape.extend_from_slice(&a.dims()[a.rank() - 2..]);
    let a = a.broadcast_as(ashape)?;
    let a = input::<T>(&a)?;
    linalg::triangular_batch_into(
        mutable_values::<T>(t, "batch_triangular_solve")?,
        &dims,
        a,
        options,
    )
}
