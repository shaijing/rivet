//! Matrix-free curvature products and compressed Jacobian/Hessian recovery.
//! A reusable linearization owns the evaluation point. No dense derivative
//! or table of basis vectors is allocated, even with unknown sparsity.
use super::{Linearization, TensorSpec, hessian_operator, linearize};
use crate::{DType, Error, Result, Tensor};
use std::sync::Arc;

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

/// Empirical uses one log-likelihood per sample. Categorical accepts logits
/// with a final class axis and averages over all other axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FisherMetric {
    Empirical,
    Categorical,
}

enum Metric {
    Identity,
    Empirical(usize),
    Categorical(Tensor, usize),
}

/// A fixed Jᵀ M J operator. The point and any outer dependencies are retained
/// by the ordinary AD plan. Each application has its own execution workspace.
pub struct CurvatureOperator {
    linear: Linearization,
    metric: Metric,
}

pub fn gauss_newton_operator(
    f: impl FnOnce(&Tensor) -> Result<Tensor>,
    x: &Tensor,
) -> Result<CurvatureOperator> {
    let (_, linear) = linearize(f, x)?;
    Ok(CurvatureOperator {
        linear,
        metric: Metric::Identity,
    })
}

/// Gauss–Newton product for the objective ½ ‖f(x)‖².
pub fn gauss_newton_product(
    f: impl FnOnce(&Tensor) -> Result<Tensor>,
    x: &Tensor,
    direction: &Tensor,
) -> Result<Tensor> {
    gauss_newton_operator(f, x)?.apply(direction)
}

pub fn fisher_operator(
    f: impl FnOnce(&Tensor) -> Result<Tensor>,
    x: &Tensor,
    metric: FisherMetric,
) -> Result<CurvatureOperator> {
    const OP: &str = "fisher_operator";
    let (output, linear) = linearize(f, x)?;
    if output.elem_count() == 0 {
        return Err(invalid(
            OP,
            "a mean Fisher metric requires at least one observation",
        ));
    }
    let metric = match metric {
        FisherMetric::Empirical => {
            if output.rank() > 1 {
                return Err(invalid(
                    OP,
                    "expected a scalar or vector of per-sample log-likelihoods",
                ));
            }
            Metric::Empirical(output.elem_count())
        }
        FisherMetric::Categorical => {
            let classes = *output
                .dims()
                .last()
                .ok_or_else(|| invalid(OP, "expected a final class axis"))?;
            Metric::Categorical(
                output.softmax(output.rank() - 1)?,
                output.elem_count() / classes,
            )
        }
    };
    Ok(CurvatureOperator { linear, metric })
}

pub fn fisher_vector_product(
    f: impl FnOnce(&Tensor) -> Result<Tensor>,
    x: &Tensor,
    direction: &Tensor,
    metric: FisherMetric,
) -> Result<Tensor> {
    fisher_operator(f, x, metric)?.apply(direction)
}

fn mean(value: Tensor, n: usize) -> Result<Tensor> {
    if value.dtype() == DType::F32 {
        value.div_scalar(n as f32)
    } else {
        value.div_scalar(n as f64)
    }
}

impl CurvatureOperator {
    pub fn apply(&self, direction: &Tensor) -> Result<Tensor> {
        let t = self.linear.apply_one(direction)?;
        let cotangent = match &self.metric {
            Metric::Identity => t,
            Metric::Empirical(n) => mean(t, *n)?,
            Metric::Categorical(p, n) => {
                let avg = t.mul(p)?.sum_keepdim(p.rank() - 1)?;
                mean(t.broadcast_sub(&avg)?.mul(p)?, *n)?
            }
        };
        self.linear.transpose_one(&cotangent)
    }
}

#[derive(Debug)]
struct Pattern {
    shape: (usize, usize),
    row_ptr: Vec<usize>,
    columns: Vec<usize>,
    // A color class contains pairwise disjoint row supports (or column
    // supports for a reverse sweep). Isolated vertices need no seed.
    forward: bool,
    labels: Vec<usize>,
    colors: usize,
}

/// Structural support in CSR order. Per-row column indices must be strictly
/// increasing. Entries may be structurally present and numerically zero.
#[derive(Clone, Debug)]
pub struct SparsityPattern(Arc<Pattern>);

fn zeros(n: usize) -> Result<Vec<usize>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::ShapeElementCountOverflow)?;
    v.resize(n, 0);
    Ok(v)
}

fn indices(n: usize) -> Result<Vec<usize>> {
    let mut v = zeros(n)?;
    for (i, val) in v.iter_mut().enumerate() {
        *val = i
    }
    Ok(v)
}

fn color(
    src_ptr: &[usize],
    src_neighbors: &[usize],
    dst_ptr: &[usize],
    dst_neighbors: &[usize],
) -> Result<(Vec<usize>, usize)> {
    let size = src_ptr.len() - 1;
    let mut labels = zeros(size)?;
    let mut marks = zeros(size)?;
    let mut colors = 0;
    for (s, window) in src_ptr.windows(2).enumerate() {
        if window[0] == window[1] {
            labels[s] = usize::MAX;
            continue;
        }
        let mut first = 0;
        for &dst in &src_neighbors[window[0]..window[1]] {
            for &other in &dst_neighbors[dst_ptr[dst]..dst_ptr[dst + 1]] {
                if other >= s {
                    break;
                }
                marks[labels[other]] = s + 1;
            }
        }
        while marks[first] == s + 1 {
            first += 1
        }
        labels[s] = first;
        colors = colors.max(first + 1);
    }
    Ok((labels, colors))
}

impl SparsityPattern {
    pub fn new(rows: usize, cols: usize, row_ptr: Vec<usize>, columns: Vec<usize>) -> Result<Self> {
        let bad = || {
            invalid(
                "sparsity_pattern",
                "expected valid CSR offsets and strictly increasing in-bounds columns",
            )
        };
        if rows.checked_add(1) != Some(row_ptr.len())
            || row_ptr.first() != Some(&0)
            || row_ptr.last() != Some(&columns.len())
            || row_ptr.windows(2).any(|w| w[0] > w[1])
        {
            return Err(bad());
        }
        let mut max_row = 0;
        for w in row_ptr.windows(2) {
            let ids = &columns[w[0]..w[1]];
            if ids.last().is_some_and(|&i| i >= cols) || ids.windows(2).any(|a| a[0] >= a[1]) {
                return Err(bad());
            }
            max_row = max_row.max(ids.len());
        }
        if columns.is_empty() {
            return Ok(Self(Arc::new(Pattern {
                shape: (rows, cols),
                row_ptr,
                columns,
                forward: true,
                labels: Vec::new(),
                colors: 0,
            })));
        }
        let mut ptr = zeros(
            cols.checked_add(1)
                .ok_or(Error::ShapeElementCountOverflow)?,
        )?;
        for &c in &columns {
            ptr[c] += 1
        }
        let max_col = *ptr.iter().max().unwrap_or(&0);
        let mut sum = 0;
        for n in &mut ptr {
            sum += *n;
            *n = sum
        }
        let mut csr_rows = zeros(columns.len())?;
        for (row, w) in row_ptr.windows(2).enumerate().rev() {
            for &col in columns[w[0]..w[1]].iter().rev() {
                ptr[col] -= 1;
                csr_rows[ptr[col]] = row;
            }
        }
        let forward = max_row < max_col || (max_row == max_col && cols <= rows);
        let (labels, colors) = if forward {
            color(&ptr, &csr_rows, &row_ptr, &columns)?
        } else {
            color(&row_ptr, &columns, &ptr, &csr_rows)?
        };
        Ok(Self(Arc::new(Pattern {
            shape: (rows, cols),
            row_ptr,
            columns,
            forward,
            labels,
            colors,
        })))
    }

    pub fn diagonal(size: usize) -> Result<Self> {
        Self::new(
            size,
            size,
            indices(
                size.checked_add(1)
                    .ok_or(Error::ShapeElementCountOverflow)?,
            )?,
            indices(size)?,
        )
    }
    pub fn shape(&self) -> (usize, usize) {
        self.0.shape
    }
    pub fn nnz(&self) -> usize {
        self.0.columns.len()
    }
    pub fn row_ptr(&self) -> &[usize] {
        &self.0.row_ptr
    }
    pub fn columns(&self) -> &[usize] {
        &self.0.columns
    }
    pub fn colors(&self) -> usize {
        self.0.colors
    }
    fn entries(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.row_ptr().windows(2).enumerate().flat_map(|(row, w)| {
            self.columns()[w[0]..w[1]]
                .iter()
                .map(move |&col| (row, col))
        })
    }
}

/// A flattened matrix with differentiable values and fixed CSR indices.
/// sweeps includes any validation probes. Supports noncontiguous inputs.
pub struct SparseDerivative {
    pattern: SparsityPattern,
    values: Tensor,
    sweeps: usize,
}

fn index(iter: impl IntoIterator<Item = usize>, device: &crate::Device) -> Result<Tensor> {
    let v = iter
        .into_iter()
        .map(|i| i64::try_from(i).map_err(|_| Error::ShapeElementCountOverflow))
        .collect::<Result<Vec<_>>>()?;
    let n = v.len();
    Tensor::from_vec(v, n, device)
}

impl SparseDerivative {
    pub fn pattern(&self) -> &SparsityPattern {
        &self.pattern
    }
    pub fn shape(&self) -> (usize, usize) {
        self.pattern.shape()
    }
    pub fn nnz(&self) -> usize {
        self.pattern.nnz()
    }
    pub fn values(&self) -> &Tensor {
        &self.values
    }
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }
    pub fn matvec(&self, v: &Tensor) -> Result<Tensor> {
        self.multiply(v, false)
    }
    pub fn transpose_matvec(&self, v: &Tensor) -> Result<Tensor> {
        self.multiply(v, true)
    }
    fn multiply(&self, v: &Tensor, transpose: bool) -> Result<Tensor> {
        let (m, n) = self.shape();
        let (m, n) = if transpose { (n, m) } else { (m, n) };
        if v.dims() != [n]
            || v.dtype() != self.values.dtype()
            || !v.device().same_device(self.values.device())
        {
            return Err(invalid(
                "sparse_matvec",
                "expected a flat vector matching the matrix signature",
            ));
        }
        let rows = index(self.pattern.entries().map(|(i, _)| i), v.device())?;
        let cols = index(self.pattern.columns().iter().copied(), v.device())?;
        let (read, write) = if transpose {
            (rows, cols)
        } else {
            (cols, rows)
        };
        let products = self.values.mul(&v.index_select(&read, 0)?)?;
        Tensor::zeros(m, v.dtype(), v.device())?.index_add(&write, &products, 0)
    }
    /// Materialize only on explicit request, after checking the byte budget.
    pub fn to_dense(&self, max_bytes: usize) -> Result<Tensor> {
        let (m, n) = self.shape();
        let count = m.checked_mul(n).ok_or(Error::ShapeElementCountOverflow)?;
        if count
            .checked_mul(self.values.dtype().size_in_bytes())
            .is_none_or(|bytes| bytes > max_bytes)
        {
            return Err(invalid(
                "sparse_to_dense",
                "dense derivative exceeds max_bytes",
            ));
        }
        let ids = index(
            self.pattern.entries().map(|(r, c)| r * n + c),
            self.values.device(),
        )?;
        Tensor::zeros(count, self.values.dtype(), self.values.device())?
            .index_add(&ids, &self.values, 0)?
            .reshape((m, n))
    }
}

fn vector(spec: &TensorSpec, mut entry: impl FnMut(usize) -> f64) -> Result<Tensor> {
    let n = spec.shape.elem_count();
    if spec.dtype == DType::F32 {
        Tensor::from_exact_iter((0..n).map(|i| entry(i) as f32), &spec.shape, &spec.device)
    } else {
        Tensor::from_exact_iter((0..n).map(entry), &spec.shape, &spec.device)
    }
}

fn sweep(l: &Linearization, forward: bool, seed: &Tensor, dtype: DType) -> Result<Tensor> {
    let y = if forward {
        l.apply_one(seed)?
    } else {
        l.transpose_one(seed)?
    };
    y.flatten_all()?.to_dtype(dtype)
}

// Each result reads a group of distinct target lanes. Concatenate the
// groups once, then restore CSR order without losing outer dependencies.
fn recover(
    l: &Linearization,
    source: &TensorSpec,
    dtype: DType,
    pattern: &SparsityPattern,
) -> Result<Tensor> {
    let p = &pattern.0;
    if pattern.nnz() == 0 {
        return Tensor::zeros(0, dtype, &source.device);
    }
    let mut groups = vec![Vec::new(); p.colors];
    for (k, (row, col)) in pattern.entries().enumerate() {
        let (in_idx, out_idx) = if p.forward { (col, row) } else { (row, col) };
        groups[p.labels[in_idx]].push((k, out_idx));
    }
    let mut order = zeros(pattern.nnz())?;
    let mut values = Vec::with_capacity(groups.len());
    let mut cursor = 0;
    for (color, group) in groups.into_iter().enumerate() {
        let d = vector(source, |i| if p.labels[i] == color { 1. } else { 0. })?;
        let y = sweep(l, p.forward, &d, dtype)?;
        for &(k, _) in &group {
            order[k] = cursor;
            cursor += 1
        }
        let select = index(group.into_iter().map(|(_, j)| j), &source.device)?;
        values.push(y.index_select(&select, 0)?);
    }
    if values.len() == 1 {
        return Ok(values.remove(0));
    }
    let stacked = Tensor::cat(&values.iter().collect::<Vec<_>>(), 0)?;
    stacked.index_select(&index(order, &source.device)?, 0)
}

fn discover(
    l: &Linearization,
    input: &TensorSpec,
    output: &TensorSpec,
) -> Result<SparseDerivative> {
    let rows = output.shape.elem_count();
    let cols = input.shape.elem_count();
    let forward = cols <= rows;
    let source = if forward { input } else { output };
    let mut entries = Vec::new();
    let mut values = Vec::new();
    for i in 0..rows.min(cols) {
        let d = vector(source, |j| if i == j { 1. } else { 0. })?;
        let y = sweep(l, forward, &d, output.dtype)?;
        let mut select = Vec::new();
        for (j, x) in y
            .detach()
            .to_dtype(DType::F64)?
            .to_vec::<f64>()?
            .into_iter()
            .enumerate()
        {
            if x != 0. {
                let (row, col) = if forward { (j, i) } else { (i, j) };
                entries.push((row, col, entries.len()));
                select.push(j)
            }
        }
        if !select.is_empty() {
            values.push(y.index_select(&index(select, &source.device)?, 0)?)
        }
    }
    entries.sort_unstable();
    let mut ptr = zeros(
        rows.checked_add(1)
            .ok_or(Error::ShapeElementCountOverflow)?,
    )?;
    for &(r, _, _) in &entries {
        ptr[r + 1] += 1
    }
    for i in 0..rows {
        ptr[i + 1] += ptr[i]
    }
    let pattern = SparsityPattern::new(rows, cols, ptr, entries.iter().map(|e| e.1).collect())?;
    let values = if entries.is_empty() {
        Tensor::zeros(0, output.dtype, &output.device)?
    } else {
        let values = Tensor::cat(&values.iter().collect::<Vec<_>>(), 0)?;
        values.index_select(&index(entries.iter().map(|e| e.2), &output.device)?, 0)?
    };
    Ok(SparseDerivative {
        pattern,
        values,
        sweeps: rows.min(cols),
    })
}

fn sparse(
    l: Linearization,
    pattern: Option<&SparsityPattern>,
    verify: bool,
) -> Result<SparseDerivative> {
    let input = l.input_specs().remove(0);
    let output = l.output_specs().remove(0);
    let Some(p) = pattern else {
        return discover(&l, &input, &output);
    };
    if p.shape() != (output.shape.elem_count(), input.shape.elem_count()) {
        return Err(invalid(
            "sparse_derivative",
            "pattern shape disagrees with flattened derivative",
        ));
    }
    let source = if p.0.forward { &input } else { &output };
    let values = recover(&l, source, output.dtype, p)?;
    let mut matrix = SparseDerivative {
        pattern: p.clone(),
        values,
        sweeps: p.colors(),
    };
    if verify && p.shape().0 != 0 && p.shape().1 != 0 {
        // Two deterministic independent sign/scale patterns detect ordinary
        // omissions. This is a diagnostic, not a proof of a global support.
        for seed in [0x67d2348, 0x29b51dc] {
            let d = vector(&input, |i| {
                (crate::random::mix_u64((i as u64) ^ seed) >> 11) as f64 / (1u64 << 52) as f64 - 1.
            })?;
            let y = sweep(&l, true, &d, output.dtype)?;
            let predicted = matrix.matvec(&d.flatten_all()?.to_dtype(output.dtype)?)?;
            let tol = if input.dtype == DType::F32 || output.dtype == DType::F32 {
                1e-4
            } else {
                1e-10
            };
            if !predicted.detach().all_close(&y.detach(), tol, tol, false)? {
                return Err(invalid(
                    "sparse_derivative",
                    "pattern verification failed; check missing entries or nonfinite derivatives",
                ));
            }
            matrix.sweeps += 1;
        }
    }
    Ok(matrix)
}

/// Recover the numeric support by unit probes, or use a supplied structural
/// over-approximation. Optional verification uses two deterministic probes.
pub fn sparse_jacobian(
    f: impl FnOnce(&Tensor) -> Result<Tensor>,
    x: &Tensor,
    pattern: Option<&SparsityPattern>,
    verify: bool,
) -> Result<SparseDerivative> {
    sparse(super::jacobian_operator(f, x)?, pattern, verify)
}

pub fn sparse_hessian(
    f: impl FnOnce(&Tensor) -> Result<Tensor>,
    x: &Tensor,
    pattern: Option<&SparsityPattern>,
    verify: bool,
) -> Result<SparseDerivative> {
    sparse(hessian_operator(f, x)?, pattern, verify)
}
