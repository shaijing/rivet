//! Strided elementwise traversal and broadcasting.
use crate::host_kernels::storage::aligned_try_iter;
use crate::host_kernels::storage::checked_slice;
use crate::host_kernels::{AlignedBuffer, AlignedBufferBuilder};
use crate::tensor::ValidatedValues;
use crate::{Error, LayoutRef, Result, StridedIndex};

/// Find the longest suffix with a constant increment for every operand.
/// A zero increment repeats one value. Each outer offset is computed once
/// per run, even when the operands have different broadcast axes.
/// Callers validate equal shapes and storage bounds before traversal.
fn elementwise_runs<const N: usize>(
    layouts: [LayoutRef<'_>; N],
) -> (usize, [usize; N], [StridedIndex<'_>; N]) {
    let runs = layouts.map(|layout| layout.strided_suffix(0));
    // Equal shapes make the shortest compatible run a suffix of all others.
    let split = runs.iter().map(|r| r.0).max().unwrap_or(0);
    let len = runs.iter().map(|r| r.1).min().unwrap_or(1);
    (
        len,
        runs.map(|r| r.2),
        layouts.map(|layout| layout.block_offsets(split)),
    )
}

pub(super) fn map_pair<T: Copy, R: Copy, U: Copy>(
    lhs: &[T],
    lhs_layout: LayoutRef<'_>,
    rhs: &[R],
    rhs_layout: LayoutRef<'_>,
    apply: impl Fn(T, R) -> Result<U>,
) -> Result<AlignedBuffer<U>> {
    if lhs_layout.shape() != rhs_layout.shape() {
        return Err(Error::ShapeMismatchBinary {
            lhs: lhs_layout.dims().to_vec(),
            rhs: rhs_layout.dims().to_vec(),
        });
    }
    let lhs = ValidatedValues::new(lhs, lhs_layout)?;
    let rhs = ValidatedValues::new(rhs, rhs_layout)?;
    if let (Some((a, end_a)), Some((b, end_b))) = (
        lhs_layout.contiguous_offsets(),
        rhs_layout.contiguous_offsets(),
    ) {
        let left = checked_slice(lhs.as_slice(), a, end_a)?;
        let right = checked_slice(rhs.as_slice(), b, end_b)?;
        return aligned_try_iter(left.iter().zip(right).map(|(&x, &y)| apply(x, y)));
    }
    let mut out = AlignedBufferBuilder::new(lhs_layout.elem_count())?;
    let (len, [sa, sb], [left, right]) = elementwise_runs([lhs_layout, rhs_layout]);
    for (a, b) in left.zip(right) {
        match (sa, sb) {
            (1, 1) => {
                for (&x, &y) in lhs.block(a, len)?.iter().zip(rhs.block(b, len)?) {
                    out.write_next(apply(x, y)?)?;
                }
            }
            (1, 0) => {
                let y = rhs.read(b);
                for &x in lhs.block(a, len)? {
                    out.write_next(apply(x, y)?)?;
                }
            }
            (0, 1) => {
                let x = lhs.read(a);
                for &y in rhs.block(b, len)? {
                    out.write_next(apply(x, y)?)?;
                }
            }
            (0, 0) => out.extend_repeated(apply(lhs.read(a), rhs.read(b))?, len)?,
            _ => {
                for i in 0..len {
                    out.write_next(apply(lhs.read(a + i * sa), rhs.read(b + i * sb))?)?;
                }
            }
        }
    }
    out.finish().map_err(Into::into)
}

pub(super) fn map_single<T: Copy, U: Copy>(
    values: &[T],
    layout: LayoutRef<'_>,
    apply: impl Fn(T) -> Result<U>,
) -> Result<AlignedBuffer<U>> {
    let values = ValidatedValues::new(values, layout)?;
    if let Some((start, end)) = layout.contiguous_offsets() {
        let slice = checked_slice(values.as_slice(), start, end)?;
        return aligned_try_iter(slice.iter().map(|&value| apply(value)));
    }
    let mut out = AlignedBufferBuilder::new(layout.elem_count())?;
    let (len, [step], [starts]) = elementwise_runs([layout]);
    for start in starts {
        if step == 0 {
            out.extend_repeated(apply(values.read(start))?, len)?;
        } else {
            for i in 0..len {
                out.write_next(apply(values.read(start + i * step))?)?;
            }
        }
    }
    out.finish().map_err(Into::into)
}

pub(super) fn where_map<T: Copy>(
    condition: &[u8],
    condition_layout: LayoutRef<'_>,
    on_true: &[T],
    true_layout: LayoutRef<'_>,
    on_false: &[T],
    false_layout: LayoutRef<'_>,
) -> Result<AlignedBuffer<T>> {
    for layout in [true_layout, false_layout] {
        if condition_layout.shape() != layout.shape() {
            return Err(Error::ShapeMismatchBinary {
                lhs: condition_layout.dims().to_vec(),
                rhs: layout.dims().to_vec(),
            });
        }
    }
    let condition = ValidatedValues::new(condition, condition_layout)?;
    let on_true = ValidatedValues::new(on_true, true_layout)?;
    let on_false = ValidatedValues::new(on_false, false_layout)?;
    let mut out = AlignedBufferBuilder::new(condition_layout.elem_count())?;
    let (len, [sc, st, sf], [conditions, t, f]) =
        elementwise_runs([condition_layout, true_layout, false_layout]);
    for ((c, a), b) in conditions.zip(t).zip(f) {
        if sc == 0 {
            if condition.read(c) != 0 {
                on_true.append_run(&mut out, a, len, st)?;
            } else {
                on_false.append_run(&mut out, b, len, sf)?;
            }
        } else {
            for i in 0..len {
                let x = on_true.read(a + i * st);
                let y = on_false.read(b + i * sf);
                out.write_next(if condition.read(c + i * sc) != 0 {
                    x
                } else {
                    y
                })?;
            }
        }
    }
    out.finish().map_err(Into::into)
}
