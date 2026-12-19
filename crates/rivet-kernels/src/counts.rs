use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::Number;

#[derive(Clone, Copy)]
pub struct Key<T>(pub T);
impl<T: Number + PartialOrd> Ord for Key<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or_else(|| self.0.is_nan().cmp(&other.0.is_nan()))
    }
}
impl<T: Number + PartialOrd> PartialOrd for Key<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<T: Number + PartialOrd> PartialEq for Key<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<T: Number + PartialOrd> Eq for Key<T> {}

pub fn lerp(a: f64, b: f64, i: usize, n: usize) -> f64 {
    if i == 0 {
        return a;
    }
    if i == n {
        return b;
    }
    let t = i as f64 / n as f64;
    if a.is_sign_negative() == b.is_sign_negative() {
        (b - a).mul_add(t, a)
    } else {
        a * (1.0 - t) + b * t
    }
}

pub fn unique<T: Number + PartialOrd>(x: &[T], values: &mut [T], counts: &mut [i64]) -> bool {
    let mut bins = BTreeMap::new();
    for &v in x {
        *bins.entry(Key(v)).or_insert(0i64) += 1
    }
    if bins.len() != values.len() || values.len() != counts.len() {
        return false;
    }
    for ((v, n), (key, count)) in values.iter_mut().zip(counts).zip(bins) {
        *v = key.0;
        *n = count;
    }
    true
}
pub fn edges<T: Number>(
    x: &[T],
    range: Option<(f64, f64)>,
    edges: &mut [f64],
) -> Result<(), &'static str> {
    let (lo, hi) = range.unwrap_or_else(|| {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in x {
            let v = v.to_f64();
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v)
            }
        }
        if lo > hi {
            (0., 1.)
        } else if lo == hi {
            (lo - 0.5, hi + 0.5)
        } else {
            (lo, hi)
        }
    });
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err("expected a finite increasing range");
    }
    let n = edges.len() - 1;
    for (i, v) in edges.iter_mut().enumerate() {
        *v = lerp(lo, hi, i, n)
    }
    if edges.windows(2).any(|w| w[0] >= w[1]) {
        return Err("bin edges must be distinct at float64 precision");
    }
    Ok(())
}

/// Count integer labels, or histogram samples using increasing bin edges.
/// The last bin includes its right edge.
pub fn accumulate<T: Number, U: crate::ReduceElement>(
    input: &[T],
    edges: Option<&[f64]>,
    weights: Option<&[U]>,
    out: &mut [U],
) -> Result<(), &'static str> {
    if weights.is_some_and(|w| w.len() != input.len()) {
        return Err("weights must match input length");
    }
    if edges.is_some_and(|e| {
        out.is_empty()
            || e.len() != out.len() + 1
            || e.windows(2)
                .any(|pair| pair[0] >= pair[1] || !pair[0].is_finite() || !pair[1].is_finite())
    }) {
        return Err("expected increasing finite bin edges");
    }
    out.fill(U::zero());
    for (i, &v) in input.iter().enumerate() {
        let bin = if let Some(edges) = edges {
            let f = v.to_f64();
            if !(edges[0]..=edges[out.len()]).contains(&f) {
                continue;
            }
            (edges.partition_point(|&e| e <= f) - 1).min(out.len() - 1)
        } else {
            usize::try_from(v.integer()).map_err(|_| "labels must be nonnegative and fit usize")?
        };
        let count = out
            .get_mut(bin)
            .ok_or("dense result exceeds max_bins; use unique_with_counts for sparse labels")?;
        *count = count.add(weights.map_or_else(|| U::from_f64(1.), |w| w[i]));
    }
    Ok(())
}

pub fn unique_len<T: Number + PartialOrd>(
    input: crate::buffer::StridedBufferRef<'_, T>,
) -> crate::buffer::Result<usize> {
    let layout = input.layout();
    if layout.checked_elem_count()? == 0 {
        return Ok(0);
    }
    let data = input.storage();
    let mut counts = BTreeMap::<Key<T>, i64>::new();
    let (split, len, step) = layout.strided_suffix(0);
    for base in layout.block_offsets(split) {
        // Collapse repeated values without looping over a huge virtual dimension.
        let visits = if step == 0 { 1 } else { len };
        let increment = i64::try_from(len / visits)
            .map_err(|_| crate::buffer::Error::ShapeElementCountOverflow)?;
        for i in 0..visits {
            let n = counts.entry(Key(data[base + i * step])).or_default();
            *n = n
                .checked_add(increment)
                .ok_or(crate::buffer::Error::ShapeElementCountOverflow)?;
        }
    }
    Ok(counts.len())
}
