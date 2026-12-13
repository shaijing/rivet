//! Bind a verified map to coefficient expressions in the enclosing trace.
//! A handle holds weak references to the arena and cannot escape it.
use super::super::{Expr, ValueId};
use super::{TensorSpec, VerifiedLinearProgram, invalid, transpose};
use crate::{Error, Result, Shape, Tensor};

#[derive(Clone, Debug)]
pub struct ExprLinearMap {
    anchor: Expr,
    captures: Vec<Expr>,
    linear: VerifiedLinearProgram,
}

/// Differentiate in independent formal positions. Use a fresh identity
/// expression per occurrence when the same value fills several arguments.
pub fn linearize_expr(outputs: &[Expr], targets: &[Expr]) -> Result<ExprLinearMap> {
    selected_expr(outputs, targets, false)
}
pub(in crate::ir) fn reverse_expr(outputs: &[Expr], targets: &[Expr]) -> Result<ExprLinearMap> {
    selected_expr(outputs, targets, true)?.transpose()
}
fn selected_expr(outputs: &[Expr], targets: &[Expr], reverse: bool) -> Result<ExprLinearMap> {
    let ambient = super::super::TRACING.with_borrow(Clone::clone);
    let anchor = targets
        .first()
        .or(outputs.first())
        .or(ambient.as_ref())
        .ok_or_else(|| invalid("linearize", 0, "expected a live trace"))?;
    for v in targets.iter().chain(outputs) {
        anchor.check_scan_peer(v)?;
    }
    let owner = anchor
        .trace
        .upgrade()
        .ok_or_else(|| invalid("linearize", 0, "expired expression"))?;
    let steps = owner
        .lock()
        .map_err(|_| invalid("linearize", 0, "trace lock poisoned"))?
        .as_ref()
        .ok_or_else(|| invalid("linearize", 0, "closed trace"))?
        .prefix(&anchor.inputs)?;
    let n = steps.len();
    let mut trace = crate::ir::Trace::new(&anchor.inputs)?;
    for group in steps.chunk_by(|_, next| next.result_index != 0) {
        trace.push_group(group, &group[0].args)?;
    }
    let p = trace.finish(
        anchor.inputs.to_vec(),
        &outputs.iter().map(Expr::id).collect::<Vec<_>>(),
    )?;
    let pair = p.linearize_selected(
        &targets.iter().map(Expr::id).collect::<Vec<_>>(),
        false,
        reverse,
    )?;
    let mut values = p
        .body
        .inputs
        .iter()
        .chain(p.body.steps.iter().map(|s| &s.spec))
        .enumerate()
        .map(|(id, spec)| Expr {
            trace: anchor.trace.clone(),
            inputs: anchor.inputs.clone(),
            id: ValueId(anchor.id.0, id),
            spec: spec.clone(),
        })
        .collect::<Vec<_>>();
    // Reuse all existing primals. Only append the newly synthesized
    // coefficients, preserving enclosing seed and capture dependencies.
    for step in &pair.primal().body.steps[n..] {
        let args = step.args.iter().map(|&id| &values[id]).collect::<Vec<_>>();
        values.push(anchor.bind(step.op.clone(), &args)?);
    }
    let captures = pair.primal().body.outputs[outputs.len()..]
        .iter()
        .map(|&id| values[id].clone())
        .collect();
    Ok(ExprLinearMap {
        anchor: anchor.clone(),
        captures,
        linear: pair.linear().clone(),
    })
}

fn leading(n: usize, s: &TensorSpec) -> Shape {
    let mut shape = vec![n];
    shape.extend_from_slice(s.shape.dims());
    shape.into()
}

impl ExprLinearMap {
    pub fn transpose(&self) -> Result<Self> {
        self.anchor.check_scan_peer(&self.anchor)?;
        Ok(Self {
            linear: transpose(&self.linear)?,
            ..self.clone()
        })
    }
    pub fn apply(&self, ds: &[Expr]) -> Result<Vec<Expr>> {
        self.anchor.check_scan_peer(&self.anchor)?;
        for d in ds {
            self.anchor.check_scan_peer(d)?;
        }
        let args = self.captures.iter().chain(ds).cloned().collect::<Vec<_>>();
        if args.is_empty() && self.linear.inputs().is_empty() {
            return self
                .linear
                .output_specs()
                .iter()
                .map(|s| {
                    self.anchor
                        .bind(super::Primitive::Scalar(0., s.dtype), &[])?
                        .broadcast_as(&s.shape)
                })
                .collect();
        }
        self.linear.0.lowered.replay(&args)
    }
    pub fn jacobian(&self, reverse: bool, chunk_size: usize) -> Result<Vec<Vec<Expr>>> {
        if chunk_size == 0 {
            return Err(invalid("jacobian", 0, "chunk_size must be positive"));
        }
        self.anchor.check_scan_peer(&self.anchor)?;
        let transposed;
        let map = if reverse {
            transposed = self.transpose()?;
            &transposed
        } else {
            self
        };
        let source = map.linear.inputs();
        let target = map.linear.output_specs();
        let mut blocks = vec![vec![]; self.linear.output_specs().len()];
        let mut axes = vec![None; map.captures.len()];
        axes.resize(axes.len() + source.len(), Some(0));
        let mut programs = std::collections::HashMap::new();
        for (i, s) in source.iter().enumerate() {
            let n = s.shape.elem_count();
            let mut rows = target
                .iter()
                .map(|t| {
                    let zero = self
                        .anchor
                        .bind(super::Primitive::Scalar(-0., t.dtype), &[])?;
                    zero.broadcast_as(leading(n, t))
                })
                .collect::<Result<Vec<_>>>()?;
            if target.iter().any(|t| t.shape.elem_count() != 0) {
                for start in (0..n).step_by(chunk_size) {
                    let width = chunk_size.min(n - start);
                    let op = match programs.entry(width) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(map.linear.0.lowered.vmap(width, &axes, &[Some(0)])?)
                        }
                    };
                    let mut args = map.captures.clone();
                    for (k, t) in source.iter().enumerate() {
                        let v = if k == i {
                            let off = isize::try_from(start)
                                .map_err(|_| Error::ShapeElementCountOverflow)?;
                            self.anchor.constant(
                                &Tensor::eye(width, n, off, t.dtype, &t.device)?
                                    .reshape(leading(width, t))?,
                            )?
                        } else {
                            self.anchor
                                .bind(super::Primitive::Scalar(0., t.dtype), &[])?
                                .broadcast_as(leading(width, t))?
                        };
                        args.push(v);
                    }
                    let tile = op.replay(&args)?;
                    if width == n {
                        rows = tile;
                    } else {
                        let ids = Tensor::arange(start as i64, (start + width) as i64, &s.device)?;
                        for (row, part) in rows.iter_mut().zip(tile) {
                            *row = row.index_add(&ids, &part, 0)?;
                        }
                    }
                }
            }
            for (j, (row, t)) in rows.into_iter().zip(&target).enumerate() {
                let mut dims = s.shape.dims().to_vec();
                dims.extend_from_slice(t.shape.dims());
                let v = row.reshape(dims)?;
                if reverse {
                    blocks[i].push(v)
                } else {
                    let rank = s.shape.rank();
                    let perm = (rank..rank + t.shape.rank())
                        .chain(0..rank)
                        .collect::<Vec<_>>();
                    blocks[j].push(v.permute(&perm)?);
                }
            }
        }
        Ok(blocks)
    }
}

/// Dense derivatives in output, first parameter, second parameter order.
/// Preflight the full result before building any basis tile.
pub fn hessian_expr(
    outputs: &[Expr],
    targets: &[Expr],
    chunk_size: usize,
    max_bytes: usize,
) -> Result<Vec<Vec<Vec<Expr>>>> {
    let overflow = || Error::InvalidArgument {
        op: "hessian",
        reason: "dense Hessian exceeds max_bytes or addressable storage",
    };
    let size = |xs: &[Expr]| {
        xs.iter().try_fold(0usize, |s, x| {
            s.checked_add(x.spec().shape.elem_count())
                .ok_or_else(overflow)
        })
    };
    let bytes = targets.iter().try_fold(0usize, |s, x| {
        s.checked_add(
            x.spec()
                .shape
                .elem_count()
                .checked_mul(x.spec().dtype.size_in_bytes())
                .ok_or_else(overflow)?,
        )
        .ok_or_else(overflow)
    })?;
    if size(outputs)?
        .checked_mul(size(targets)?)
        .and_then(|n| n.checked_mul(bytes))
        .is_none_or(|n| n > max_bytes || n > isize::MAX as usize)
    {
        return Err(overflow());
    }
    let first = linearize_expr(outputs, targets)?.jacobian(true, chunk_size)?;
    let rows = first.into_iter().flatten().collect::<Vec<_>>();
    let second = linearize_expr(&rows, targets)?.jacobian(false, chunk_size)?;
    let mut iter = second.into_iter();
    Ok(outputs
        .iter()
        .map(|_| iter.by_ref().take(targets.len()).collect())
        .collect())
}

/// Certify the original expressions as homogeneous in the selected formal
/// arguments before transposing. All outer dependencies remain coefficients.
pub fn linear_transpose_expr(outputs: &[Expr], targets: &[Expr]) -> Result<ExprLinearMap> {
    let map = linearize_expr(outputs, targets)?;
    let a = &map.anchor;
    let trace = a
        .trace
        .upgrade()
        .ok_or_else(|| invalid("linear_transpose", 0, "expired trace"))?;
    let instructions = trace
        .lock()
        .map_err(|_| invalid("linear_transpose", 0, "trace lock poisoned"))?;
    let body = instructions
        .as_ref()
        .ok_or_else(|| invalid("linear_transpose", 0, "closed trace"))?
        .prefix(&a.inputs)?;
    let n = a.inputs.len();
    let mut inputs = a.inputs.to_vec();
    inputs.extend(targets.iter().map(|x| x.spec().clone()));
    let vars = targets
        .iter()
        .enumerate()
        .map(|(j, x)| (x.id(), n + j))
        .collect::<std::collections::HashMap<_, _>>();
    let mut slots = (0..n)
        .map(|id| vars.get(&id).copied().unwrap_or(id))
        .collect::<Vec<_>>();
    let mut rewritten = crate::ir::Trace::new(&inputs)?;
    for (i, op) in body.iter().enumerate() {
        if let Some(&id) = vars.get(&(n + i)) {
            slots.push(id);
            continue;
        }
        let args = op.args.iter().map(|&j| slots[j]).collect::<Vec<_>>();
        slots.push(rewritten.push(op.op.clone(), &args, &op.spec)?);
    }
    let p = rewritten
        .finish(
            inputs,
            &outputs.iter().map(|x| slots[x.id()]).collect::<Vec<_>>(),
        )?
        .pruned();
    drop(instructions);
    super::custom::homogeneous(&p, n)?;
    map.transpose()
}

/// One Hessian-vector product without constructing a dense basis.
pub fn hvp_expr(output: &Expr, targets: &[Expr], directions: &[Expr]) -> Result<Vec<Expr>> {
    let gradients = output.grad_wrt(targets)?;
    linearize_expr(&gradients, targets)?.apply(directions)
}
