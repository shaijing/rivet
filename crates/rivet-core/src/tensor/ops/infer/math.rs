use super::*;

pub(crate) fn reduce(c: &Context) -> Result<Vec<InferredTensor>> {
    let x = c.x();
    let p = c.p;
    let d = if matches!(c.id, MaskedSum | MaskedMean | CosineSimilarity) {
        if c.id == CosineSimilarity {
            same_dtype(c.xs[1].dtype, x.dtype)?;
        } else {
            require_mask(c.xs[1].dtype)?;
        }
        c.broadcast()?.into_dims()
    } else {
        x.dims().to_vec()
    };
    let d = reduction_plan(c.id, &d, p)?.shape.into_dims();
    let dtype = reduction_dtype(c.id, x.dtype);
    let mut out = vec![c.tensor(&d, dtype)];
    if c.id.primitive().schema.output == OpOutput::Pair {
        let other = if matches!(c.id, VarMean | VarMeanDims | StdMean | StdMeanDims) {
            dtype
        } else {
            DType::I64
        };
        out.push(c.tensor(&d, other));
    }
    Ok(out)
}

pub(crate) fn reduction_dtype(id: OpId, input: DType) -> DType {
    match id {
        ArgMin | ArgMax | ArgMinKeepdim | ArgMaxKeepdim => DType::I64,
        Quantile | Percentile => DType::F64,
        _ => input,
    }
}
pub(crate) struct ReductionPlan {
    pub axes: Vec<usize>,
    pub keep: bool,
    pub shape: Shape,
    pub correction: usize,
}

pub(crate) fn reduction_plan(id: OpId, d: &[usize], p: &InferOptions) -> Result<ReductionPlan> {
    let missing = |reason| Error::InvalidArgument {
        op: id.name(),
        reason,
    };
    let dims = || p.dims.as_deref().ok_or_else(|| missing("expected dims"));
    let rank = d.len();
    let mut selected = match id {
        SumAll | MeanAll | MaxAll | MinAll | ProdAll | Any | All | Norm | NormL1 => {
            (0..rank).collect()
        }
        MaskedMean | MaskedSum if p.dims.is_none() && p.dim.is_none() => (0..rank).collect(),
        LogSumExp | LogSumExpDims | LogSumExpKeepdim => log_sum_exp_axes(dims()?, rank)?,
        _ if p.dims.is_some() && id.primitive().schema.parameters.contains(&"dims") => {
            axes(dims()?, rank)?
        }
        _ => vec![resolve(
            p.dim.ok_or_else(|| missing("expected dim"))?,
            rank,
        )?],
    };
    selected.sort_unstable();
    let correction = if id.primitive().schema.parameters.contains(&"correction") {
        p.correction.unwrap_or(1)
    } else {
        1
    };
    let keep = p.keepdim && id.primitive().schema.parameters.contains(&"keepdim");
    finish_reduction(id, d, selected, correction, keep)
}

// Fixed single-output reductions either select one axis or reduce all axes.
// Their schema has no correction or keepdim option.
pub(crate) fn fixed_reduction(id: OpId, d: &[usize], dim: Option<isize>) -> Result<ReductionPlan> {
    let selected = match dim {
        Some(axis) => vec![resolve(axis, d.len())?],
        None => (0..d.len()).collect(),
    };
    finish_reduction(id, d, selected, 1, false)
}

pub(crate) fn dims_plan(
    id: OpId,
    d: &[usize],
    dims: &[isize],
    keep: bool,
) -> Result<ReductionPlan> {
    let selected = if matches!(id, LogSumExp | LogSumExpDims | LogSumExpKeepdim) {
        log_sum_exp_axes(dims, d.len())?
    } else {
        let mut axes = axes(dims, d.len())?;
        axes.sort_unstable();
        axes
    };
    finish_reduction(id, d, selected, 1, keep)
}

fn log_sum_exp_axes(dims: &[isize], rank: usize) -> Result<Vec<usize>> {
    let mut axes = dims
        .iter()
        .map(|&i| resolve(i, rank))
        .collect::<Result<Vec<_>>>()?;
    axes.sort_unstable();
    axes.dedup();
    Ok(axes)
}

pub(crate) fn stats_plan(
    id: OpId,
    d: &[usize],
    dims: &[isize],
    keep: bool,
    correction: usize,
) -> Result<ReductionPlan> {
    let mut selected = axes(dims, d.len())?;
    selected.sort_unstable();
    finish_reduction(id, d, selected, correction, keep)
}

fn finish_reduction(
    id: OpId,
    d: &[usize],
    selected: Vec<usize>,
    correction: usize,
    keep: bool,
) -> Result<ReductionPlan> {
    if matches!(
        id,
        Min | Max
            | MinDims
            | MaxDims
            | Mean
            | MinAll
            | MaxAll
            | MeanAll
            | MinKeepdim
            | MaxKeepdim
            | MeanKeepdim
            | MeanDims
            | ArgMin
            | ArgMax
            | ArgMinKeepdim
            | ArgMaxKeepdim
            | MinWithIndices
            | MaxWithIndices
            | Median
            | MedianWithIndices
            | NanMin
            | NanMax
            | Quantile
            | Percentile
            | LogSumExp
            | LogSumExpDims
            | LogSumExpKeepdim
    ) && let Some(&dim) = selected.iter().find(|&&i| d[i] == 0)
    {
        return Err(Error::EmptyReduction { op: id.name(), dim });
    }
    if matches!(
        id,
        Var | VarKeepdim
            | VarWithCorrection
            | VarDims
            | VarMean
            | VarMeanDims
            | Std
            | StdKeepdim
            | StdWithCorrection
            | StdDims
            | StdMean
            | StdMeanDims
    ) {
        if let Some(&dim) = selected.iter().find(|&&i| d[i] == 0) {
            return Err(Error::EmptyReduction { op: id.name(), dim });
        }
        let width = selected
            .iter()
            .fold(1usize, |width, &i| width.saturating_mul(d[i]));
        if width <= correction {
            return Err(Error::InvalidReduction {
                op: id.name(),
                dim: selected.first().copied().unwrap_or(0),
                minimum: correction.saturating_add(1),
                actual: width,
            });
        }
    }
    let keep = matches!(
        id,
        SumKeepdim
            | MeanKeepdim
            | MinKeepdim
            | MaxKeepdim
            | ProdKeepdim
            | VarKeepdim
            | StdKeepdim
            | ArgMinKeepdim
            | ArgMaxKeepdim
            | LogSumExpKeepdim
    ) || keep;
    let shape = Shape::from(d).reduced(&selected, keep);
    Ok(ReductionPlan {
        axes: selected,
        keep,
        shape,
        correction,
    })
}

pub(crate) fn order(c: &Context) -> Result<Vec<InferredTensor>> {
    let mut d = c.x().dims().to_vec();
    if c.id == Cumsum && d.is_empty() {
        return c.like(&d);
    }
    let i = if c.id == ArgsortLastDim {
        d.len()
            .checked_sub(1)
            .ok_or(Error::InvalidDim { dim: 0, rank: 0 })?
    } else {
        c.axis()?
    };
    if matches!(c.id, TopK | ArgTopK | TopKWithIndices) {
        let k = c.p.k.ok_or(c.err("expected k"))?;
        if k > d[i] {
            return Err(Error::InvalidTopK { k, size: d[i] });
        }
        d[i] = k;
    }
    let value = c.tensor(&d, c.x().dtype);
    let index = c.tensor(&d, DType::I64);
    Ok(match c.id {
        Argsort | ArgsortLastDim | ArgTopK => vec![index],
        SortWithIndices | TopKWithIndices | Cummin | Cummax => vec![value, index],
        _ => vec![value],
    })
}

pub(crate) fn linear(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let mut d = c.x().dims().to_vec();
    let p = c.p;
    match c.id {
        Cross => {
            let s = c.broadcast()?;
            c.require(
                s.dims()[resolve(c.dim()?, s.rank())?] == 3,
                "expected axis of length three",
            )?;
            return c.like(s.dims());
        }
        Cov => {
            let i = c.axis()?;
            let correction = p.correction.unwrap_or(1);
            if d[i] <= correction {
                return Err(Error::InvalidReduction {
                    op: c.id.name(),
                    dim: i,
                    minimum: correction.saturating_add(1),
                    actual: d[i],
                });
            }
            d.remove(i);
            if let Some(&last) = d.last() {
                d.push(last);
            }
        }
        Diag if d.len() == 1 => d = vec![add(d[0], p.offset.unsigned_abs())?; 2],
        Trace | Diagonal | Diag => {
            let (i, j) = if c.id == Diag {
                c.require(d.len() == 2, "expected vector or matrix")?;
                (0, 1)
            } else {
                let a = axes(c.dims()?, d.len())?;
                c.require(a.len() == 2, "expected two axes")?;
                (a[0], a[1])
            };
            let mut rows = d[i];
            let mut cols = d[j];
            if p.offset < 0 {
                rows = rows.saturating_sub(p.offset.unsigned_abs())
            } else {
                cols = cols.saturating_sub(p.offset as usize)
            }
            d.remove(i.max(j));
            d.remove(i.min(j));
            if c.id != Trace {
                d.push(rows.min(cols));
            }
        }
        Tril | Triu => c.require(d.len() >= 2, "expected matrix")?,
        _ => return Err(c.err("unexpected linear operation")),
    }
    c.like(&d)
}

pub(crate) fn contraction(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let a = c.x().dims();
    let p = c.p;
    if matches!(c.id, LayerNorm | RmsNorm) {
        let s = c.sizes()?;
        c.require(
            !s.is_empty() && !s.contains(&0) && a.ends_with(&s),
            "invalid normalized shape",
        )?;
        for x in &c.xs[1..] {
            Layout::contiguous(&x.shape)
                .as_ref()
                .broadcast_as(s.as_slice())?;
        }
        return c.like(a);
    }
    if c.id == Einsum {
        let shapes: Vec<_> = c.xs.iter().map(TensorSpec::dims).collect();
        return c.like(&super::super::contractions::einsum_shape(
            &p.equation,
            &shapes,
        )?);
    }
    let b = c.xs[1].dims();
    let (left, right) = if c.id == TensordotAxes {
        let n = c.n()?;
        c.require(n <= a.len() && n <= b.len(), "invalid contraction count")?;
        ((a.len() - n..a.len()).collect(), (0..n).collect())
    } else {
        (axes(&p.source, a.len())?, axes(&p.destination, b.len())?)
    };
    c.require(
        left.len() == right.len() && left.iter().zip(&right).all(|(&i, &j)| a[i] == b[j]),
        "invalid contraction axes",
    )?;
    let mut out = vec![];
    for (s, group) in [(a, left), (b, right)] {
        for (i, &n) in s.iter().enumerate() {
            if !group.contains(&i) {
                out.push(n);
            }
        }
    }
    c.like(&out)
}
