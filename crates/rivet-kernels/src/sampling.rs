use crate::ReduceElement;

/// Sample one contiguous row, reusing the caller's category workspace.
pub fn sample_row<T: ReduceElement>(
    row: &[T],
    replacement: bool,
    uniform: impl FnMut(u32) -> f64,
    workspace: &mut crate::Workspace<(f64, i64)>,
    out: &mut [i64],
) -> Result<(), &'static str> {
    let draws = draws(
        row.iter().copied(),
        out.len(),
        replacement,
        uniform,
        workspace,
    )?;
    for (v, i) in out.iter_mut().zip(draws) {
        *v = i;
    }
    Ok(())
}

/// Also supports strided input and exact-size writers for host construction.
pub fn draws<T: ReduceElement>(
    row: impl Iterator<Item = T>,
    samples: usize,
    replacement: bool,
    mut uniform: impl FnMut(u32) -> f64,
    weights: &mut crate::Workspace<(f64, i64)>,
) -> Result<impl ExactSizeIterator<Item = i64>, &'static str> {
    weights.clear();
    if samples != 0 {
        for (i, v) in row.enumerate() {
            let w = v.to_f64();
            if !w.is_finite() || w < 0.0 {
                return Err("weights must be finite and nonnegative");
            }
            if w > 0.0 {
                weights.values.push((w, i as i64));
            }
        }
        if weights.is_empty() || (!replacement && weights.len() < samples) {
            return Err("not enough positive weights");
        }
    }
    let mut sum = 0.0;
    if replacement {
        let max = weights.iter().map(|w| w.0).fold(0.0, f64::max);
        for (weight, _) in weights.iter_mut() {
            sum += *weight / max;
            *weight = sum;
        }
    } else {
        // Exponential races in log space avoid over/underflow for extreme weights.
        for (weight, _) in weights.iter_mut() {
            let uniform = uniform(52) + f64::EPSILON / 2.0;
            *weight = libm::log(-libm::log(uniform)) - libm::log(*weight);
        }
        let cmp = |a: &(f64, i64), b: &(f64, i64)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if samples < weights.len() {
            weights.select_nth_unstable_by(samples, cmp);
        }
        weights[..samples].sort_unstable_by(cmp);
    }
    Ok((0..samples).map(move |i| {
        let j = if replacement {
            let draw = uniform(53) * sum;
            weights
                .partition_point(|w| w.0 <= draw)
                .min(weights.len() - 1)
        } else {
            i
        };
        weights[j].1
    }))
}
