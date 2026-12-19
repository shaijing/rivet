//! Shape rules for dense, real, unbatched LAPACK operations.

use crate::tensor::ops::infer::*;

fn matrix(c: &Context) -> Result<(usize, usize)> {
    c.uniform()?;
    let [m, n] = *c.x().dims() else {
        return Err(c.err("expected a rank-two matrix"));
    };
    if c.xs
        .iter()
        .flat_map(|x| x.dims())
        .any(|&d| d > i32::MAX as usize)
    {
        return Err(c.err("matrix dimension exceeds the LAPACK integer range"));
    }
    Ok((m, n))
}

fn square(c: &Context) -> Result<usize> {
    let (m, n) = matrix(c)?;
    c.require(m == n, "expected a square matrix")?;
    Ok(n)
}

pub(crate) fn lapack_square(c: &Context) -> Result<Vec<InferredTensor>> {
    let n = square(c)?;
    c.like(&[n, n])
}

pub(crate) fn solve(c: &Context) -> Result<Vec<InferredTensor>> {
    let n = square(c)?;
    let b = c.xs[1].dims();
    c.require(
        matches!(b, [m] | [m, _] if *m == n),
        "expected RHS shape [n] or [n, nrhs]",
    )?;
    c.like(b)
}

pub(crate) fn determinant(c: &Context) -> Result<Vec<InferredTensor>> {
    square(c)?;
    c.like(&[])
}

pub(crate) fn lu(c: &Context) -> Result<Vec<InferredTensor>> {
    let (m, n) = matrix(c)?;
    let k = m.min(n);
    let dt = c.x().dtype;
    Ok(vec![
        c.tensor(&[m, m], dt),
        c.tensor(&[m, k], dt),
        c.tensor(&[k, n], dt),
    ])
}

pub(crate) fn qr(c: &Context) -> Result<Vec<InferredTensor>> {
    let (m, n) = matrix(c)?;
    let k = m.min(n);
    let dt = c.x().dtype;
    Ok(vec![c.tensor(&[m, k], dt), c.tensor(&[k, n], dt)])
}

pub(crate) fn svd(c: &Context) -> Result<Vec<InferredTensor>> {
    let (m, n) = matrix(c)?;
    let k = m.min(n);
    let dt = c.x().dtype;
    Ok(vec![
        c.tensor(&[m, k], dt),
        c.tensor(&[k], dt),
        c.tensor(&[k, n], dt),
    ])
}

pub(crate) fn eigh(c: &Context) -> Result<Vec<InferredTensor>> {
    let n = square(c)?;
    let dt = c.x().dtype;
    Ok(vec![c.tensor(&[n], dt), c.tensor(&[n, n], dt)])
}
