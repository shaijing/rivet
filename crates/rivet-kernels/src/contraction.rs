//! Dense contractions. Strides are precomputed once per subscript.

use crate::Number;

pub fn einsum<T: Number>(inputs: &[&[T]], sizes: &[usize], strides: &[Vec<usize>], out: &mut [T]) {
    if out.is_empty() {
        return;
    }
    let n: usize = sizes.iter().product();
    let width = n / out.len();
    let mut indices = vec![0; sizes.len()];
    let mut offsets = vec![0; inputs.len()];
    for y in out {
        let mut sum = T::zero();
        for _ in 0..width {
            let mut product = inputs[0][offsets[0]];
            for j in 1..inputs.len() {
                product = product.mul(inputs[j][offsets[j]])
            }
            sum = sum.add(product);
            for axis in (0..sizes.len()).rev() {
                indices[axis] += 1;
                if indices[axis] < sizes[axis] {
                    for (off, s) in offsets.iter_mut().zip(strides) {
                        *off += s[axis]
                    }
                    break;
                }
                indices[axis] = 0;
                for (off, s) in offsets.iter_mut().zip(strides) {
                    *off -= s[axis] * (sizes[axis] - 1)
                }
            }
        }
        *y = sum;
    }
}

pub fn covariance<T: Number>(
    x: &[T],
    dims: &[usize],
    axis: usize,
    correction: usize,
    out: &mut [T],
) {
    if out.is_empty() {
        return;
    }
    let n = dims[axis];
    if dims.len() == 1 {
        out[0] = crate::stats::moments(x.iter().copied(), n, correction, false)
            .unwrap()
            .0;
        return;
    }
    let last = if axis == dims.len() - 1 {
        axis - 1
    } else {
        dims.len() - 1
    };
    let features = dims[last];
    let inner: usize = dims[axis + 1..].iter().product();
    let mut centered = vec![0.; features * n];
    for (batch, row) in out.chunks_exact_mut(features * features).enumerate() {
        for j in 0..features {
            let offset = |i: usize| {
                if last < axis {
                    (batch * features + j) * n + i
                } else {
                    let k = batch * features + j;
                    (k / inner * n + i) * inner + k % inner
                }
            };
            let origin = x[offset(0)].to_f64();
            let col = &mut centered[j * n..(j + 1) * n];
            for (i, v) in col.iter_mut().enumerate() {
                *v = x[offset(i)].to_f64() - origin
            }
            let mean = col.iter().sum::<f64>() / n as f64;
            for v in col {
                *v -= mean
            }
        }
        for j in 0..features {
            for k in j..features {
                let prod = (0..n)
                    .map(|i| centered[j * n + i] * centered[k * n + i])
                    .sum::<f64>();
                let v = T::from_f64(prod / (n - correction) as f64);
                row[j * features + k] = v;
                row[k * features + j] = v
            }
        }
    }
}
