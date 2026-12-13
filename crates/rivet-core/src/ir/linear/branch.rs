//! A selected linear map carries one homogeneous input. Each branch owns
//! a verified body. The selector and residuals are always primal slots.
use super::super::{Branch, Instruction, make_ir};
use super::{
    Draft, LinearOp, Primitive, Program, ResidualId, TangentId, TensorSpec, VerifiedLinearProgram,
    invalid, transpose,
};
use crate::Result;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(super) struct Selection {
    source: Branch,
    arms: Arc<[VerifiedLinearProgram]>,
    pub captures: Vec<ResidualId>,
}

impl Selection {
    pub fn adjoint(&self, b: &Draft) -> Result<Self> {
        Ok(Self {
            source: self.source.clone(),
            arms: self
                .arms
                .iter()
                .map(transpose)
                .collect::<Result<Vec<_>>>()?
                .into(),
            captures: self
                .captures
                .iter()
                .map(|id| ResidualId(b.arena, id.1))
                .collect(),
        })
    }
    pub fn infer(&self, b: &Draft, d: &TensorSpec) -> Result<TensorSpec> {
        let mut captures = self.captures.iter().map(|id| {
            b.residuals
                .get(id.1)
                .filter(|_| id.0 == b.arena)
                .ok_or_else(|| invalid("branch", id.1, "invalid residual"))
        });
        let selector = captures
            .next()
            .ok_or_else(|| invalid("branch", 0, "missing selector"))??;
        let out = self.arms[0].output_specs().remove(0);
        for arm in &*self.arms {
            if arm.inputs() != std::slice::from_ref(d)
                || arm.output_specs() != std::slice::from_ref(&out)
            {
                return Err(invalid("branch", 0, "incompatible linear region"));
            }
            for expected in arm.residual_specs() {
                if captures.next().transpose()? != Some(expected) {
                    return Err(invalid("branch", 0, "residual signature mismatch"));
                }
            }
        }
        if captures.next().is_some() || selector.shape.rank() > out.shape.rank() {
            return Err(invalid("branch", 0, "invalid branch signature"));
        }
        Ok(out)
    }
    pub fn lower(&self, b: &Draft, d: TangentId, id: usize) -> Result<(Primitive, Vec<usize>)> {
        let mut specs = self.captures[1..]
            .iter()
            .map(|r| b.residuals[r.1].clone())
            .collect::<Vec<_>>();
        specs.push(b.specs[d.1].clone());
        let mut offset = 0;
        let mut programs = Vec::new();
        for arm in &*self.arms {
            let n = arm.residual_specs().len();
            let p = make_ir(
                |args| {
                    let mut actual = args[offset..offset + n].to_vec();
                    actual.push(
                        args.last()
                            .expect("one direction after the residual slots")
                            .clone(),
                    );
                    arm.0.lowered.replay(&actual)
                },
                &specs,
            )?;
            programs.push(p);
            offset += n;
        }
        Ok((
            Primitive::Branch(self.source.derive(programs)?),
            self.captures.iter().map(|r| r.1).chain([id]).collect(),
        ))
    }
}

impl Draft {
    pub(super) fn selection(
        &mut self,
        source: &Branch,
        step: &Instruction,
        primal: &mut Program,
        ds: &[Option<TangentId>],
        mut save: impl FnMut(&mut Self, usize, &TensorSpec) -> ResidualId,
    ) -> Result<Option<TangentId>> {
        let mut total = None;
        for (pos, &d) in ds[1..].iter().enumerate() {
            let Some(d) = d else { continue };
            let mut captures = vec![save(self, step.args[0], primal.spec(step.args[0]))];
            let mut arms = Vec::new();
            for (chosen, region) in source.arms.iter().enumerate() {
                let pair = region.linearize_one(Some(pos))?;
                // Mapped choices evaluate every arm before selecting the
                // outputs. Keep each complete residual in that case: a
                // shared feature vector can look just like a lane vector.
                if primal.spec(step.args[0]).shape.rank() != 0 {
                    let mut p = pair.primal().clone();
                    p.outputs.remove(0);
                    let p = p.pruned();
                    let mut slots = step.args[1..].to_vec();
                    for mut instruction in p.steps {
                        for id in &mut instruction.args {
                            *id = slots[*id];
                        }
                        slots.push(primal.inputs.len() + primal.steps.len());
                        primal.steps.push(instruction);
                    }
                    for result in p.outputs {
                        let id = slots[result];
                        captures.push(save(self, id, primal.spec(id)));
                    }
                    arms.push(pair.linear().clone());
                    continue;
                }
                // Inactive arms emit typed zeros without evaluating a
                // coefficient from an unselected (possibly singular) path.
                for (j, spec) in pair.linear().residual_specs().iter().enumerate() {
                    let mut active = pair.primal().clone();
                    active.outputs = vec![active.outputs[1 + j]];
                    let active = active.pruned();
                    let zero = make_ir(
                        |args| {
                            Ok(vec![
                                args[0]
                                    .bind(Primitive::Scalar(0., spec.dtype), &[])?
                                    .broadcast_as(&spec.shape)?,
                            ])
                        },
                        region.inputs(),
                    )?;
                    let cases = source
                        .arms
                        .iter()
                        .enumerate()
                        .map(|(i, _)| {
                            if i == chosen {
                                active.clone()
                            } else {
                                zero.clone()
                            }
                        })
                        .collect();
                    let id = primal.inputs.len() + primal.steps.len();
                    primal.steps.push(Instruction {
                        op: Primitive::Branch(source.derive(cases)?),
                        args: step.args.clone(),
                        spec: spec.clone(),
                    });
                    captures.push(save(self, id, spec));
                }
                arms.push(pair.linear().clone());
            }
            let selection = Selection {
                source: source.clone(),
                arms: arms.into(),
                captures,
            };
            let term = self.push(LinearOp::Branch(Box::new(selection), d))?;
            self.add(&mut total, term)?;
        }
        Ok(total)
    }
}
