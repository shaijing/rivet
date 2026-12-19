use crate::{Number, ReduceElement};

pub fn moments<T: Number>(
    mut group: impl Iterator<Item = T>,
    width: usize,
    correction: usize,
    std_dev: bool,
) -> Option<(T, T)> {
    if width <= correction {
        return None;
    }
    // Welford on differences from the first observation avoids rounding
    // small increments away when values share a large common offset.
    let first = group.next()?;
    let mut integer_sum = if T::DTYPE.is_int() {
        first.integer()
    } else {
        0
    };
    let origin = first.to_f64();
    let mut sum = origin;
    let mut average = 0.0;
    let mut m2 = if origin.is_finite() { 0.0 } else { f64::NAN };
    for (i, x) in group.enumerate() {
        let centered = if T::DTYPE.is_int() {
            integer_sum += x.integer();
            (x.integer() - first.integer()) as f64
        } else {
            sum += x.to_f64();
            x.to_f64() - origin
        };
        let delta = centered - average;
        average += delta / (i + 2) as f64;
        m2 += delta * (centered - average);
    }
    let mean = if T::DTYPE.is_int() {
        T::from_integer(integer_sum / width as i128)
    } else if average.is_finite() {
        T::from_f64(origin + average)
    } else {
        T::from_f64(sum / width as f64)
    };
    let variance = m2 / (width - correction) as f64;
    Some((
        T::from_f64(if std_dev { variance.sqrt() } else { variance }),
        mean,
    ))
}

/// Axis groups are traversed in logical order without transposing the input.
pub fn reduce<T: Number>(
    x: &[T],
    dims: &[usize],
    axes: &[usize],
    variance: Option<(usize, bool)>,
    out: &mut [T],
    mut means: Option<&mut [T]>,
) {
    if out.is_empty() {
        return;
    }
    let width = x.len() / out.len();
    let mut outer = Vec::new();
    let mut inner = Vec::new();
    let mut stride = 1;
    for (i, &n) in dims.iter().enumerate().rev() {
        if axes.contains(&i) {
            inner.push((n, stride))
        } else {
            outer.push((n, stride))
        }
        stride *= n;
    }
    let offset = |mut index: usize, plan: &[(usize, usize)]| {
        let mut j = 0;
        for &(n, s) in plan {
            j += index % n * s;
            index /= n
        }
        j
    };
    let contiguous = axes.iter().copied().eq(dims.len() - axes.len()..dims.len());
    for (i, y) in out.iter_mut().enumerate() {
        let start = if contiguous {
            i * width
        } else {
            offset(i, &outer)
        };
        let group = (0..width).map(|j| x[start + if contiguous { j } else { offset(j, &inner) }]);
        if let Some((correction, std_dev)) = variance {
            let (v, m) =
                moments(group, width, correction, std_dev).expect("validated reduction width");
            *y = v;
            if let Some(ref mut dst) = means {
                dst[i] = m
            }
        } else if T::DTYPE.is_int() {
            *y = T::from_integer(group.map(Number::integer).sum::<i128>() / width as i128)
        } else {
            *y = T::from_f64(group.map(ReduceElement::to_f64).sum::<f64>() / width as f64)
        }
    }
}
