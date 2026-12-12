use super::{Action, Draft, LinearOp, ResidualId, VerifiedLinearProgram};
use crate::{Result, Shape};

impl<R: Clone> Action<R> {
    // The only transpose table for these instructions. Both immediate
    // application and SSA construction consume this ordered sequence.
    pub(in crate::autograd) fn adjoint(
        &self,
        input: &Shape,
        output: &Shape,
        mut emit: impl FnMut(Self) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Scale(_) | Self::Neg => emit(self.clone()),
            Self::Reshape(_) => emit(Self::Reshape(input.clone())),
            Self::Cast(from, to) => emit(Self::Cast(*to, *from)),
            Self::Index(action) => emit(Self::Index(action.transpose())),
            Self::Permute(axes) => {
                let mut inverse = vec![0; axes.len()];
                for (i, &a) in axes.iter().enumerate() {
                    inverse[a] = i;
                }
                emit(Self::Permute(inverse))
            }
            Self::Sum(axes, keep) => {
                if !keep && output.rank() != 0 {
                    let mut dims = input.dims().to_vec();
                    for &a in axes {
                        dims[a] = 1;
                    }
                    emit(Self::Reshape(dims.into()))?;
                }
                emit(Self::Broadcast(input.clone()))
            }
            Self::Broadcast(_) => {
                let leading = output.rank() - input.rank();
                let axes = (0..output.rank())
                    .filter(|&a| a < leading || output.dims()[a] != input.dims()[a - leading])
                    .collect::<Vec<_>>();
                if !axes.is_empty() {
                    emit(Self::Sum(axes, true))?;
                }
                if leading != 0 {
                    emit(Self::Reshape(input.clone()))?;
                }
                Ok(())
            }
        }
    }
}

/// Reverse an immutable proof and verify the resulting program again.
pub fn transpose(program: &VerifiedLinearProgram) -> Result<VerifiedLinearProgram> {
    if let Some(existing) = program.0.transpose.get() {
        return Ok(existing.clone());
    }
    let body = &program.0.body;
    let mut b = Draft::new(&program.output_specs());
    b.residuals = body.residuals.clone();
    let mut slots = vec![None; body.specs.len()];
    for (i, &root) in program.0.outputs.iter().enumerate() {
        b.add(&mut slots[root.1], b.input(i))?;
    }
    for (i, op) in body.ops.iter().enumerate().rev() {
        let pos = body.inputs + i;
        let Some(mut g) = slots[pos].take() else {
            continue;
        };
        match op {
            LinearOp::Replay(pair, r, x, reverse) => {
                let rebound = ResidualId(b.arena, r.1);
                let term = b.push(LinearOp::Replay(pair.clone(), rebound, g, !reverse))?;
                b.add(&mut slots[x.1], term)?;
            }
            LinearOp::Branch(branch, x) => {
                let term = b.push(LinearOp::Branch(Box::new(branch.adjoint(&b)?), g))?;
                b.add(&mut slots[x.1], term)?;
            }
            LinearOp::Matrix(m, x) => {
                let adjoint = super::matrix::Matrix {
                    factor: ResidualId(b.arena, m.factor.1),
                    transposed: !m.transposed,
                    ..*m
                };
                let term = b.push(LinearOp::Matrix(adjoint, g))?;
                b.add(&mut slots[x.1], term)?;
            }
            LinearOp::Zero(_) => {}
            LinearOp::Add(a, c) => {
                b.add(&mut slots[a.1], g)?;
                b.add(&mut slots[c.1], g)?;
            }
            LinearOp::Apply(action, x) => {
                action.adjoint(&body.specs[x.1].shape, &body.specs[pos].shape, |term| {
                    let rebound = term.map(|r| ResidualId(b.arena, r.1));
                    g = b.apply(rebound, g)?;
                    Ok(())
                })?;
                b.add(&mut slots[x.1], g)?;
            }
        }
    }
    let outputs = slots
        .into_iter()
        .take(body.inputs)
        .enumerate()
        .map(|(i, v)| match v {
            Some(v) => Ok(v),
            None => b.push(LinearOp::Zero(body.specs[i].clone())),
        })
        .collect::<Result<_>>()?;
    let result = b.finish(outputs)?;
    Ok(program.0.transpose.get_or_init(|| result).clone())
}
