use super::*;
use rivet_kernels::indexing::*;

fn checked(op: &'static str, value: i64, size: usize) -> Result<usize> {
    let index = usize::try_from(value).map_err(|_| Error::NegativeIndex { op, value })?;
    if index >= size {
        return Err(Error::InvalidIndex { op, index, size });
    }
    Ok(index)
}

pub(super) fn apply<E: Element>(id: OpId, p: &P, x: &[Input<'_>], out: &mut [E]) -> Result<()> {
    use OpId::*;
    let a = x[0].slice::<E>()?;
    let dims = x[0].dims();
    let op = id.name();
    let axis = match p {
        P::Dim(d) => crate::tensor::resolve_axis(*d, dims.len())?,
        P::None if id == Embedding => 0,
        _ => return Err(invalid(id)),
    };
    let width = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product();
    let idx = x[1].integers()?;
    let name = if matches!(id, Embedding) {
        "index_select"
    } else {
        op
    };
    let indices = idx
        .iter()
        .copied()
        .map(|j| checked(name, j, width))
        .collect::<Result<Vec<_>>>()?;
    match id {
        IndexSelect | Embedding => take(a, width, inner, &indices, out),
        Gather => {
            for (i, y) in out.iter_mut().enumerate() {
                *y = a[gather_offset(i, dims, x[1].dims(), axis, indices[i])]
            }
        }
        Scatter | ScatterAdd => {
            out.copy_from_slice(a);
            let offsets = indices
                .iter()
                .enumerate()
                .map(|(i, &j)| Ok::<usize, Error>(gather_offset(i, dims, x[1].dims(), axis, j)));
            update(
                out,
                x[2].slice()?,
                &x[2].map(x[1].dims())?,
                offsets,
                id == ScatterAdd,
            )?;
        }
        IndexAdd => {
            out.copy_from_slice(a);
            let mut shape = dims.to_vec();
            shape[axis] = indices.len();
            let offsets = (0..crate::tensor::checked_element_count(&shape)?).map(|i| {
                Ok::<usize, Error>(
                    (i / inner / indices.len() * width + indices[i / inner % indices.len()])
                        * inner
                        + i % inner,
                )
            });
            update(
                out,
                x[2].slice()?,
                &x[2].map(&shape)?,
                offsets,
                id == IndexAdd,
            )?;
        }
        _ => return Err(invalid(id)),
    }
    Ok(())
}
