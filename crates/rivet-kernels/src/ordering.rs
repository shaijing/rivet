use crate::ReduceElement;
use std::cmp::Ordering;
// Only NaNs are unordered for Rivet's numeric dtypes. Keep them last in
// either direction. The caller breaks ties by original position.
#[inline]
pub fn compare<T: PartialOrd>(a: T, b: T, descending: bool) -> Ordering {
    match a.partial_cmp(&b) {
        Some(order) if descending => order.reverse(),
        Some(order) => order,
        None => a
            .partial_cmp(&a)
            .is_none()
            .cmp(&b.partial_cmp(&b).is_none()),
    }
}

// Keep the least desirable selected index at the root. The comparator
// includes position, so a later tied candidate never displaces an earlier one.
fn sift_down(heap: &mut [usize], mut parent: usize, cmp: &impl Fn(&usize, &usize) -> Ordering) {
    loop {
        let mut child = 2 * parent + 1;
        if child >= heap.len() {
            return;
        }
        if child + 1 < heap.len() && cmp(&heap[child], &heap[child + 1]).is_lt() {
            child += 1;
        }
        if !cmp(&heap[parent], &heap[child]).is_lt() {
            return;
        }
        heap.swap(child, parent);
        parent = child;
    }
}

pub fn select_prefix(
    positions: &mut [usize],
    width: usize,
    k: usize,
    cmp: impl Fn(&usize, &usize) -> Ordering,
) -> &mut [usize] {
    if positions.len() < width {
        for (index, slot) in positions.iter_mut().enumerate() {
            *slot = index;
        }
        for parent in (0..k / 2).rev() {
            sift_down(positions, parent, &cmp);
        }
        for index in k..width {
            if cmp(&index, &positions[0]).is_lt() {
                positions[0] = index;
                sift_down(positions, 0, &cmp);
            }
        }
    } else if k < width {
        // The previous row left a permutation of all positions.
        positions.select_nth_unstable_by(k, cmp);
    }
    &mut positions[..k]
}

// A quantile interpolates between values, so it has no source index.
// Partition once and find the least value on the high side when needed.
pub fn quantile<T: ReduceElement + PartialOrd>(
    positions: &mut [usize],
    value: impl Fn(usize) -> T,
    q: f64,
) -> f64 {
    let width = positions.len();
    if width == 0 {
        return value(0).to_f64();
    } // Broadcast lane.
    if (0..width).any(|i| value(i).is_nan()) {
        return f64::NAN;
    }
    let rank = q * (width - 1) as f64;
    let lower = (rank as usize).min(width - 1);
    let cmp = |&i: &usize, &j: &usize| compare(value(i), value(j), false);
    let (_, mid, upper) = positions.select_nth_unstable_by(lower, cmp);
    let a = value(*mid).to_f64();
    let weight = rank.fract();
    if weight == 0.0 || upper.is_empty() {
        return a;
    }
    let b = value(*upper.iter().min_by(|a, b| cmp(a, b)).expect("nonempty")).to_f64();
    if a == b {
        a
    } else {
        (1.0 - weight) * a + weight * b
    }
}

#[derive(Clone, Copy)]
pub enum Selection {
    Prefix {
        k: usize,
        descending: bool,
        sorted: bool,
    },
    Median,
    NanMean,
}
/// Caller-supplied scratch is reused across rows and across calls.
pub fn select<T: ReduceElement + PartialOrd>(
    x: &[T],
    width: usize,
    inner: usize,
    kind: Selection,
    mut values: Option<&mut [T]>,
    mut indices: Option<&mut [i64]>,
    scratch: &mut Vec<usize>,
) {
    if width == 0 {
        if matches!(kind, Selection::NanMean)
            && let Some(y) = values
        {
            y.fill(T::from_f64(f64::NAN));
        }
        return;
    }
    let k = match kind {
        Selection::Prefix { k, .. } => k,
        _ => 1,
    };
    if k == 0 || x.is_empty() {
        return;
    }
    let capacity = match kind {
        Selection::Prefix { .. } if k <= width / 8 => k,
        Selection::NanMean => 0,
        _ => width,
    };
    scratch.clear();
    scratch.extend(0..capacity);
    for lane in 0..x.len() / width {
        let base = lane / inner * width * inner + lane % inner;
        let start = lane / inner * k * inner + lane % inner;
        let get = |i: usize| x[base + i * inner];
        let mut put = |j: usize, i: usize, v: T| {
            if let Some(y) = &mut values {
                y[start + j * inner] = v
            }
            if let Some(y) = &mut indices {
                y[start + j * inner] = i as i64
            }
        };
        match kind {
            Selection::Prefix {
                k,
                descending,
                sorted,
            } => {
                let cmp =
                    |&i: &usize, &j: &usize| compare(get(i), get(j), descending).then(i.cmp(&j));
                let chosen = select_prefix(scratch, width, k, cmp);
                if sorted {
                    chosen.sort_unstable_by(cmp)
                } else {
                    chosen.sort_unstable()
                }
                for (j, &i) in chosen.iter().enumerate() {
                    put(j, i, get(i))
                }
            }
            Selection::Median => {
                let i = (0..width).find(|&i| get(i).is_nan()).unwrap_or_else(|| {
                    *scratch
                        .select_nth_unstable_by((width - 1) / 2, |&i, &j| {
                            compare(get(i), get(j), false).then(i.cmp(&j))
                        })
                        .1
                });
                put(0, i, get(i));
            }
            Selection::NanMean => {
                let mut sum = 0.;
                let mut n = 0usize;
                for v in (0..width).map(get).filter(|v| !v.is_nan()) {
                    sum += v.to_f64();
                    n += 1
                }
                put(0, 0, T::from_f64(sum / n as f64));
            }
        }
    }
}

pub fn quantiles<T: ReduceElement + PartialOrd>(
    x: &[T],
    width: usize,
    inner: usize,
    q: f64,
    out: &mut [f64],
) {
    if out.is_empty() {
        return;
    }
    let mut positions = (0..width).collect::<Vec<_>>();
    for (lane, y) in out.iter_mut().enumerate() {
        let base = lane / inner * width * inner + lane % inner;
        *y = quantile(&mut positions, |i| x[base + i * inner], q)
    }
}
