//! Broadcast batch products and accumulation.
use super::*;

pub(crate) fn batched<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
) -> Result<AlignedBuffer<T>> {
    batched_fused(lhs, rhs, None, 1.0, 0.0, false)
}

#[derive(Clone, Copy)]
struct BatchParameters {
    count: usize,
    m: usize,
    n: usize,
    k: usize,
    matrix_len: usize,
    len: usize,
}

fn batch_parameters<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    output_dims: Option<&[usize]>,
    reduce: bool,
) -> Result<BatchParameters> {
    let rank = lhs.layout.dims().len();
    if rank < 2 || rhs.layout.dims().len() != rank {
        return Err(Error::MatmulShapeMismatch {
            lhs: lhs.layout.dims().to_vec(),
            rhs: rhs.layout.dims().to_vec(),
        });
    }
    let batch_dims = &lhs.layout.dims()[..rank - 2];
    let (m, k, n) = (
        lhs.layout.dims()[rank - 2],
        lhs.layout.dims()[rank - 1],
        rhs.layout.dims()[rank - 1],
    );
    if rhs.layout.dims()[..rank - 2] != *batch_dims || rhs.layout.dims()[rank - 2] != k {
        return Err(Error::MatmulShapeMismatch {
            lhs: lhs.layout.dims().to_vec(),
            rhs: rhs.layout.dims().to_vec(),
        });
    }
    let count = batch_dims
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
        .ok_or(Error::ShapeElementCountOverflow)?;
    let matrix_len = m.checked_mul(n).ok_or(Error::StorageOutOfBounds)?;
    if let Some(dims) = output_dims {
        let expected_rank = if reduce { 2 } else { rank };
        let expected_batch = if reduce { &[][..] } else { batch_dims };
        if dims.len() != expected_rank
            || dims[..expected_rank - 2] != *expected_batch
            || dims[expected_rank - 2..] != [m, n]
        {
            let mut expected = expected_batch.to_vec();
            expected.extend_from_slice(&[m, n]);
            return Err(Error::ShapeMismatchBinary {
                lhs: dims.to_vec(),
                rhs: expected,
            });
        }
    }
    let len = if reduce {
        matrix_len
    } else {
        count
            .checked_mul(matrix_len)
            .ok_or(Error::StorageOutOfBounds)?
    };
    Ok(BatchParameters {
        count,
        m,
        n,
        k,
        matrix_len,
        len,
    })
}

pub(crate) fn batched_fused<T: LinearFloat>(
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    add: Option<Input<'_, T>>,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> Result<AlignedBuffer<T>> {
    let parameters = batch_parameters(lhs, rhs, add.map(|input| input.layout.dims()), reduce)?;
    let beta = if add.is_some() {
        T::from_f64(beta)
    } else {
        T::from_f64(0.0)
    };
    let has_add = beta != T::from_f64(0.0);
    let alpha = T::from_f64(alpha);
    if !has_add
        && parameters.count != 0
        && parameters.len != 0
        && parameters.k != 0
        && alpha != T::from_f64(0.0)
        && let Some(batch) = StridedBatch::new(lhs, rhs, parameters.count, reduce)
    {
        let mut output = AlignedBufferBuilder::new(parameters.len)?;
        // SAFETY: beta is zero, all matrix spans are validated, and the
        // first product for every output overwrites the destination.
        if unsafe { output.try_initialize(|ptr| T::strided_product(&batch, ptr, alpha, beta)) } {
            return output.finish().map_err(Into::into);
        }
    }
    let mut output = seed(add, parameters.len, if has_add { 1.0 } else { 0.0 })?;
    batched_accumulate(
        output.as_mut_slice(),
        lhs,
        rhs,
        (alpha, beta),
        reduce,
        parameters,
    )?;
    Ok(output)
}

/// Validates all dimensions before changing the exclusive output. Inputs are
/// borrowed; neither packing nor an intermediate output allocation is needed.
pub(crate) fn batched_into<T: LinearFloat>(
    output: &mut [T],
    dims: &[usize],
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    alpha: f64,
    beta: f64,
    reduce: bool,
) -> Result<()> {
    let parameters = batch_parameters(lhs, rhs, Some(dims), reduce)?;
    if output.len() != parameters.len {
        return Err(Error::StorageOutOfBounds);
    }
    batched_accumulate(
        output,
        lhs,
        rhs,
        (T::from_f64(alpha), T::from_f64(beta)),
        reduce,
        parameters,
    )
}

fn batched_accumulate<T: LinearFloat>(
    output: &mut [T],
    lhs: Input<'_, T>,
    rhs: Input<'_, T>,
    (alpha, beta): (T, T),
    reduce: bool,
    parameters: BatchParameters,
) -> Result<()> {
    let BatchParameters {
        count,
        m,
        n,
        k,
        matrix_len,
        ..
    } = parameters;
    let rank = lhs.layout.dims().len();
    let batch_dims = &lhs.layout.dims()[..rank - 2];
    if count == 0 || m == 0 || n == 0 || k == 0 || alpha == T::from_f64(0.0) {
        scale(output, beta.to_f64());
        return Ok(());
    }
    if let Some(batch) = StridedBatch::new(lhs, rhs, count, reduce) {
        // SAFETY: the destination is initialized, exclusive and has the
        // validated length of all output matrices.
        if unsafe { T::strided_product(&batch, output.as_mut_ptr(), alpha, beta) } {
            return Ok(());
        }
    }
    let lhs_offsets = crate::StridedIndex::new(
        batch_dims,
        &lhs.layout.stride()[..rank - 2],
        lhs.layout.start_offset(),
    );
    let rhs_offsets = crate::StridedIndex::new(
        batch_dims,
        &rhs.layout.stride()[..rank - 2],
        rhs.layout.start_offset(),
    );
    let lhs_layout = Layout::new((m, k).into(), lhs.layout.stride()[rank - 2..].to_vec(), 0)?;
    let rhs_layout = Layout::new((k, n).into(), rhs.layout.stride()[rank - 2..].to_vec(), 0)?;
    let row_step = m.checked_mul(lhs_layout.stride()[0]);
    let mut offsets = lhs_offsets.zip(rhs_offsets).peekable();
    let mut expanded_lhs_layout = None;
    let mut batch = 0;
    while let Some((lhs_offset, rhs_offset)) = offsets.next() {
        let mut group = 1;
        // Partial broadcasts can still share the RHS across adjacent,
        // consecutive LHS matrices. A reduction cannot combine them here.
        if !reduce && let Some(step) = row_step {
            let mut previous = lhs_offset;
            while let Some(&(next_lhs, next_rhs)) = offsets.peek() {
                if next_rhs != rhs_offset || previous.checked_add(step) != Some(next_lhs) {
                    break;
                }
                offsets.next();
                previous = next_lhs;
                group += 1;
            }
        }
        let rows = m * group;
        let layout = if group == 1 {
            &lhs_layout
        } else {
            if expanded_lhs_layout
                .as_ref()
                .is_none_or(|layout: &Layout| layout.dims()[0] != rows)
            {
                expanded_lhs_layout = Some(Layout::new(
                    (rows, k).into(),
                    lhs_layout.stride().to_vec(),
                    0,
                )?);
            }
            expanded_lhs_layout.as_ref().expect("group layout")
        };
        // Input validated the full backing span. The zero-offset matrix
        // descriptors are reused against each logical group's subslice.
        let lhs = Input {
            values: &lhs.values[lhs_offset..],
            layout: layout.as_ref(),
        };
        let rhs = Input {
            values: &rhs.values[rhs_offset..],
            layout: rhs_layout.as_ref(),
        };
        let start = if reduce { 0 } else { batch * matrix_len };
        let beta = if reduce && batch != 0 {
            T::from_f64(1.0)
        } else {
            beta
        };
        multiply_scaled(
            &Product {
                lhs,
                rhs,
                m: rows,
                n,
                k,
            },
            &mut output[start..start + matrix_len * group],
            alpha,
            beta,
        )?;
        batch += group;
    }
    Ok(())
}
