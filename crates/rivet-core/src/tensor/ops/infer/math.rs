use super::*;

pub(crate) fn reduce(c: &Context) -> Result<Vec<InferredTensor>> {
    let x = c.x();
    let p = c.p;
    let d = if matches!(c.id, MaskedSum | MaskedMean | CosineSimilarity) {
        same_dtype(
            c.xs[1].dtype,
            if c.id == CosineSimilarity {
                x.dtype
            } else {
                DType::U8
            },
        )?;
        c.broadcast()?.into_dims()
    } else {
        x.dims().to_vec()
    };
    let d = reduction_plan(c.id, &d, p)?.shape.into_dims();
    let dtype = reduction_dtype(c.id, x.dtype);
    let mut out = vec![c.tensor(&d, dtype)];
    if c.id.definition().schema.output == OpOutput::Pair {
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
        LogSumExp | LogSumExpDims | LogSumExpKeepdim => {
            let mut a = dims()?
                .iter()
                .map(|&i| resolve(i, rank))
                .collect::<Result<Vec<_>>>()?;
            a.sort_unstable();
            a.dedup();
            a
        }
        _ if p.dims.is_some() && id.definition().schema.parameters.contains(&"dims") => {
            axes(dims()?, rank)?
        }
        _ => vec![resolve(
            p.dim.ok_or_else(|| missing("expected dim"))?,
            rank,
        )?],
    };
    selected.sort_unstable();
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
    let correction = if id.definition().schema.parameters.contains(&"correction") {
        p.correction.unwrap_or(1)
    } else {
        1
    };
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
    ) || (p.keepdim && id.definition().schema.parameters.contains(&"keepdim"));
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
        resolve(-1, d.len())?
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

pub(super) fn matmul_shape(a: &[usize], b: &[usize], batched: bool) -> Result<Vec<usize>> {
    let ([left @ .., m, k], [right @ .., inner, n]) = (a, b) else {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.to_vec(),
            rhs: b.to_vec(),
        });
    };
    if k != inner || (!batched && (!left.is_empty() || !right.is_empty())) {
        return Err(Error::MatmulShapeMismatch {
            lhs: a.to_vec(),
            rhs: b.to_vec(),
        });
    }
    let mut d = Shape::from(left)
        .broadcast_shape_binary_op(&Shape::from(right))?
        .into_dims();
    d.extend([*m, *n]);
    Ok(d)
}

pub(crate) fn matrix(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let a = c.x().dims();
    let p = c.p;
    let b = c.xs.get(1).map_or(&[][..], TensorSpec::dims);
    let mut out = a.to_vec();
    match c.id {
        Matmul => return c.like(&matrix_shape(a, b)?),
        BroadcastMatmul => out = matmul_shape(a, b, true)?,
        Dot | Outer => {
            c.require(a.len() == 1 && b.len() == 1, "expected vectors")?;
            if c.id == Dot {
                same_shape(a, b)?;
                out.clear()
            } else {
                out.push(b[0]);
            }
        }
        Gram | MatrixCopy => {
            c.require(a.len() == 2, "expected a matrix")?;
            if c.id == Gram {
                out = vec![a[usize::from(p.transpose)]; 2]
            } else if p.transpose {
                out.reverse();
            }
        }
        Mv | BatchMv | BatchAddmv | Addmv => {
            let (m, v) = if c.xs.len() == 3 {
                (b, c.xs[2].dims())
            } else {
                (a, b)
            };
            let ([left @ .., nr, nc], [right @ .., k]) = (m, v) else {
                return Err(c.err("expected matrix and vector"));
            };
            let (rows, cols) = if p.transpose && matches!(c.id, BatchMv | BatchAddmv) {
                (nc, nr)
            } else {
                (nr, nc)
            };
            c.require(
                cols == k
                    && (matches!(c.id, BatchMv | BatchAddmv)
                        || (left.is_empty() && right.is_empty())),
                "incompatible matrix and vector",
            )?;
            out = Shape::from(left)
                .broadcast_shape_binary_op(&Shape::from(right))?
                .into_dims();
            out.push(*rows);
            if c.xs.len() == 3 {
                same_shape(a, &out)?;
            }
        }
        Addmm | Addbmm | Baddbmm => {
            let mut s = matmul_shape(b, c.xs[2].dims(), c.id != Addmm)?;
            if c.id == Addbmm {
                s.drain(..s.len() - 2);
            }
            same_shape(a, &s)?;
        }
        Addr | SymmetricRank1Update | SymmetricRank2Update => {
            c.require(a.len() == 2 && b == [a[0]], "invalid rank update")?;
            if c.id != Addr {
                c.require(a[0] == a[1], "expected square matrix")?;
            }
            if c.xs.len() == 3 {
                same_shape(c.xs[2].dims(), &[a[1]])?;
            }
        }
        GramUpdate | SymmetricRank2kUpdate => {
            c.require(b.len() == 2, "expected matrix")?;
            same_shape(a, &[b[usize::from(p.transpose)]; 2])?;
            if c.xs.len() == 3 {
                same_shape(b, c.xs[2].dims())?;
            }
        }
        _ => {
            let batched = matches!(c.id, BatchTriangularSolve | BatchTriangularSolveVector);
            let vector = matches!(
                c.id,
                BatchTriangularSolveVector | TriangularMv | SymmetricMv
            ) || (b.len() == 1
                && matches!(c.id, TriangularSolve | TriangularSolveWithOptions)
                && !p.right_side);
            let width = if vector { 1 } else { 2 };
            let [left @ .., m, n] = a else {
                return Err(c.err("expected a matrix"));
            };
            c.require(
                m == n && b.len() >= width,
                "invalid structured matrix operands",
            )?;
            let (right, tail) = b.split_at(b.len() - width);
            c.require(
                tail[usize::from(!vector && p.right_side)] == *n
                    && (batched || (left.is_empty() && right.is_empty())),
                "incompatible right hand side",
            )?;
            out = Shape::from(left)
                .broadcast_shape_binary_op(&Shape::from(right))?
                .into_dims();
            out.extend(tail);
        }
    }
    c.like(&out)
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
            c.require(
                d[i] > p.correction.unwrap_or(1),
                "insufficient observations",
            )?;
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
            same_shape(x.dims(), &s)?;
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

pub(in crate::tensor::ops) fn matrix_shape(a: &[usize], b: &[usize]) -> Result<[usize; 2]> {
    match (a, b) {
        ([m, k], [inner, n]) if k == inner => Ok([*m, *n]),
        _ => Err(Error::MatmulShapeMismatch {
            lhs: a.to_vec(),
            rhs: b.to_vec(),
        }),
    }
}

// Reuse the corresponding functional operation's matrix rules. An in-place
// destination may never expand, including when a solve broadcasts its batches.
fn exact_destination(
    c: &Context,
    source: OpId,
    inputs: &[TensorSpec],
) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    let expected = source.infer(inputs, c.p)?;
    let shape = expected.tensors[0]
        .concrete()
        .ok_or_else(|| c.err("expected concrete matrix shape"))?;
    same_shape(c.x().dims(), shape.dims())?;
    Ok(vec![])
}

pub(crate) fn matrix_update(c: &Context, source: OpId) -> Result<Vec<InferredTensor>> {
    exact_destination(c, source, c.xs)
}

pub(crate) fn matrix_overwrite(c: &Context, source: OpId) -> Result<Vec<InferredTensor>> {
    exact_destination(c, source, &c.xs[1..])
}

pub(crate) fn solve_into(c: &Context, source: OpId) -> Result<Vec<InferredTensor>> {
    exact_destination(c, source, &[c.xs[1].clone(), c.xs[0].clone()])
}
