//! Dense, row-major indexing. Metadata is validated by the caller.

use crate::{Broadcast, Number};

pub fn update<T: Number, E>(
    out: &mut [T],
    source: &[T],
    map: &Broadcast,
    offsets: impl Iterator<Item = Result<usize, E>>,
    add: bool,
) -> Result<(), E> {
    for (i, pos) in offsets.enumerate() {
        let v = source[map.offset(i)];
        let y = &mut out[pos?];
        *y = if add { y.add(v) } else { v };
    }
    Ok(())
}

pub fn take<T: Copy>(src: &[T], width: usize, inner: usize, indices: &[usize], out: &mut [T]) {
    if out.is_empty() {
        return;
    }
    for (dst, block) in out
        .chunks_exact_mut(inner * indices.len())
        .zip(src.chunks_exact(width * inner))
    {
        for (row, &i) in dst.chunks_exact_mut(inner).zip(indices) {
            row.copy_from_slice(&block[i * inner..(i + 1) * inner]);
        }
    }
}

pub fn reverse_offset(mut pos: usize, dims: &[usize], reverse: &[usize]) -> usize {
    if reverse.is_empty() {
        return pos;
    }
    let (mut step, mut result) = (1, 0);
    for (axis, &n) in dims.iter().enumerate().rev() {
        let i = pos % n;
        result += step
            * if reverse.contains(&axis) {
                n - i - 1
            } else {
                i
            };
        step *= n;
        pos /= n
    }
    result
}

pub fn gather_offset(
    mut pos: usize,
    src: &[usize],
    dst: &[usize],
    axis: usize,
    index: usize,
) -> usize {
    let (mut step, mut result) = (1, 0);
    for i in (0..src.len()).rev() {
        result += step * if i == axis { index } else { pos % dst[i] };
        step *= src[i];
        pos /= dst[i];
    }
    result
}

/// Gather physical offsets into an exact-size output writer without a staging vector.
pub fn gather_offsets<T: Copy, E: From<crate::buffer::Error>>(
    values: &[T],
    offsets: impl ExactSizeIterator<Item = Result<usize, E>>,
) -> impl ExactSizeIterator<Item = Result<T, E>> {
    offsets.map(move |offset| {
        values
            .get(offset?)
            .copied()
            .ok_or_else(|| crate::buffer::Error::StorageOutOfBounds.into())
    })
}
