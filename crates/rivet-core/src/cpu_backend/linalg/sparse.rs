//! Sparse Gaussian elimination with row pivoting. Column incidence sets
//! track fill-in and restrict each pivot search to actual nonzeros.
use super::{AlignedBuffer, AlignedBufferBuilder, Input, LinearFloat};
use crate::cpu_backend::index::IndexElement;
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::InvalidArgument {
            op: "sparse_solve",
            reason: "nonfinite coefficient or overflow during elimination",
        })
    }
}

pub(crate) fn solve<T: LinearFloat>(
    values: Input<'_, T>,
    rows: &[i64],
    cols: &[i64],
    b: Input<'_, T>,
) -> Result<AlignedBuffer<T>> {
    let [n, width] = *b.layout.dims() else {
        unreachable!("canonical RHS")
    };
    let mut a = vec![BTreeMap::<usize, f64>::new(); n];
    let mut active = vec![BTreeSet::<usize>::new(); n];
    // Keep the original coordinate order for AD, even when duplicate
    // values cancel here and can be dropped from the numerical structure.
    for ((&i, &j), offset) in rows.iter().zip(cols).zip(values.layout.strided_index()) {
        let (i, j) = (i.to_index("sparse_solve")?, j.to_index("sparse_solve")?);
        if i >= n || j >= n {
            return Err(Error::InvalidIndex {
                op: "sparse_solve",
                index: i.max(j),
                size: n,
            });
        }
        let entry = a[i].entry(j).or_default();
        *entry = finite(*entry + values.values[offset].to_f64())?;
    }
    for (i, row) in a.iter_mut().enumerate() {
        row.retain(|&j, t| *t != 0. && active[j].insert(i));
    }
    let len = b.layout.checked_elem_count()?;
    let mut rhs = AlignedBufferBuilder::new(len)?;
    for i in b.layout.strided_index() {
        rhs.write_next(b.values[i].to_f64())?;
    }
    let mut work = rhs.finish()?;
    let rhs = work.as_mut_slice();
    let mut order = Vec::with_capacity(n);
    for k in 0..n {
        let mut candidates = std::mem::take(&mut active[k]);
        let pivot = candidates
            .iter()
            .copied()
            .max_by(|&i, &j| a[i][&k].abs().total_cmp(&a[j][&k].abs()))
            .ok_or(Error::SingularMatrix { index: k })?;
        candidates.remove(&pivot);
        order.push(pivot);
        let row = std::mem::take(&mut a[pivot]);
        for &j in row.keys().skip(1) {
            active[j].remove(&pivot);
        }
        for i in candidates {
            let multiplier = a[i].remove(&k).expect("active pivot column") / row[&k];
            for (&j, &coefficient) in row.iter().skip(1) {
                let entry = a[i].entry(j).or_default();
                *entry = finite(*entry - multiplier * coefficient)?;
                if *entry == 0. {
                    a[i].remove(&j);
                    active[j].remove(&i);
                } else {
                    active[j].insert(i);
                }
            }
            for c in 0..width {
                rhs[i * width + c] -= multiplier * rhs[pivot * width + c];
            }
        }
        a[pivot] = row;
    }
    // Physical rows stay in place. order[j] owns the solved j-th component.
    for (k, &i) in order.iter().enumerate().rev() {
        for (&j, &coefficient) in a[i].iter().skip(1) {
            for c in 0..width {
                rhs[i * width + c] -= coefficient * rhs[order[j] * width + c];
            }
        }
        for c in 0..width {
            rhs[i * width + c] /= a[i][&k];
        }
    }
    let mut out = AlignedBufferBuilder::new(len)?;
    for i in order {
        out.extend_exact(
            rhs[i * width..(i + 1) * width]
                .iter()
                .copied()
                .map(T::from_f64),
        )?;
    }
    out.finish()
}
