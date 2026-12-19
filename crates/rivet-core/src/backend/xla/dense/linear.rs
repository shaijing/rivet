use super::*;
use crate::host_kernels::kernels::linalg::{
    Input as Matrix,
    extensions::{self, ExtendedFloat},
};
use crate::tensor::ops::{RankOptions, RankUpdate};
use crate::{Layout, TriangularOptions};
use rivet_kernels::lapack::Factor;
pub(super) fn apply<F: ExtendedFloat + Factor + BufferElement>(
    id: OpId,
    p: &P,
    x: &[Input<'_>],
    out: &mut [F],
) -> Result<()> {
    use OpId::*;
    let a = x[0].slice::<F>()?;
    let dims = x[0].dims();
    let n = dims[0];
    match id {
        Solve => {
            out.copy_from_slice(x[1].slice()?);
            F::solve(
                n,
                x[1].dims().get(1).copied().unwrap_or(1),
                &mut a.to_vec(),
                out,
            )?;
        }
        Det => out[0] = F::determinant(n, &mut a.to_vec())?,
        Inv => {
            out.copy_from_slice(a);
            F::inverse(n, out)?
        }
        SymmetricRank1Update | SymmetricRank2Update | GramUpdate | SymmetricRank2kUpdate => {
            let kind = match id {
                SymmetricRank1Update => RankUpdate::One,
                SymmetricRank2Update => RankUpdate::Two,
                GramUpdate => RankUpdate::Gram,
                _ => RankUpdate::TwoK,
            };
            let options = match *p {
                P::RankUpdate { alpha, beta, upper } => RankOptions {
                    kind,
                    alpha,
                    beta,
                    upper,
                    transpose: false,
                },
                P::GramUpdate {
                    alpha,
                    beta,
                    upper,
                    transpose,
                } => RankOptions {
                    kind,
                    alpha,
                    beta,
                    upper,
                    transpose,
                },
                _ => return Err(invalid(id)),
            };
            let layout = Layout::contiguous(x[1].dims());
            let b = Matrix::new(x[1].slice()?, layout.as_ref())?;
            let c = x
                .get(2)
                .map(|c| Matrix::new(c.slice()?, layout.as_ref()))
                .transpose()?;
            out.copy_from_slice(a);
            extensions::rank_update_into(out, dims, b, c, options)?;
        }
        _ => {
            let symmetric = matches!(id, SymmetricMatmul | SymmetricMv | SymmetricMatmulWithSide);
            let options = match *p {
                P::Upper { upper } => TriangularOptions {
                    upper,
                    ..Default::default()
                },
                P::Symmetric { upper, side } => TriangularOptions {
                    upper,
                    side,
                    ..Default::default()
                },
                P::Triangle {
                    upper,
                    unit_diagonal,
                } => TriangularOptions {
                    upper,
                    unit_diagonal,
                    ..Default::default()
                },
                P::Triangular { options } => options,
                _ => return Err(invalid(id)),
            };
            let left = Layout::contiguous(dims);
            let right = match x[1].dims() {
                [n] => Layout::contiguous([*n, 1]),
                d => Layout::contiguous(d),
            };
            extensions::structured_into(
                Matrix::new(a, left.as_ref())?,
                Matrix::new(x[1].slice()?, right.as_ref())?,
                options,
                false,
                symmetric,
                out,
            )?;
        }
    }
    Ok(())
}

pub(super) fn einsum<E: Element>(equation: &str, x: &[Input<'_>], out: &mut [E]) -> Result<()> {
    let shapes = x.iter().map(Input::dims).collect::<Vec<_>>();
    let mut labels = Vec::new();
    let (mut order, sizes) = crate::tensor::ops::contractions::parse_labels(
        equation,
        &shapes,
        |s| *s,
        |_, l| {
            labels.push(l);
            Ok(())
        },
    )?;
    for &key in sizes.keys() {
        if !order.contains(&key) {
            order.push(key)
        }
    }
    let dims = order.iter().map(|k| sizes[k]).collect::<Vec<_>>();
    crate::tensor::checked_element_count(&dims)?;
    let mut strides = Vec::new();
    for (shape, labels) in shapes.iter().zip(labels) {
        let mut s = vec![0; dims.len()];
        let mut step = 1;
        for (&n, key) in shape.iter().zip(labels).rev() {
            if n != 1 {
                s[order
                    .iter()
                    .position(|&k| k == key)
                    .ok_or_else(|| invalid(OpId::Einsum))?] += step
            }
            step *= n
        }
        strides.push(s);
    }
    let inputs = x.iter().map(Input::slice).collect::<Result<Vec<_>>>()?;
    rivet_kernels::contraction::einsum(&inputs, &dims, &strides, out);
    Ok(())
}
