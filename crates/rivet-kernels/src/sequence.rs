use crate::Number;

pub fn lengths_to_mask<T: Number>(
    lengths: &[T],
    width: usize,
    left: bool,
    out: &mut [u8],
) -> Result<(), &'static str> {
    if lengths.len().checked_mul(width) != Some(out.len()) {
        return Err("invalid mask size");
    }
    out.fill(0);
    for (i, v) in lengths.iter().enumerate() {
        let n = usize::try_from(v.integer()).map_err(|_| "length must be a nonnegative index")?;
        if n > width {
            return Err("max_len is shorter than a sequence");
        }
        let base = i * width + if left { width - n } else { 0 };
        out[base..base + n].fill(1);
    }
    Ok(())
}

/// Pad a single item of a batch. Left padding applies to the sequence axis.
pub fn pad<T: Copy>(
    src: &[T],
    dims: &[usize],
    shape: &[usize],
    fill: T,
    left: bool,
    out: &mut [T],
) {
    if src.is_empty() {
        out.fill(fill);
        return;
    }
    let common = dims.iter().zip(shape).rposition(|(d, n)| d != n);
    let Some(axis) = common else {
        out.copy_from_slice(src);
        return;
    };
    if axis == 0 {
        let start = if left { out.len() - src.len() } else { 0 };
        out[..start].fill(fill);
        out[start..start + src.len()].copy_from_slice(src);
        out[start + src.len()..].fill(fill);
        return;
    }
    out.fill(fill);
    let block = dims[axis..].iter().product::<usize>();
    let stride = shape[axis..].iter().product::<usize>();
    for (mut index, row) in src.chunks_exact(block).enumerate() {
        let (mut pos, mut step) = (0, stride);
        for (&d, &n) in dims[..axis].iter().zip(shape).rev() {
            pos += index % d * step;
            step *= n;
            index /= d;
        }
        out[pos..pos + block].copy_from_slice(row);
    }
}
