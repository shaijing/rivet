//! Emit linear SSA directly into the Pliron builder. Runtime bindings only
//! contain closed operators, never operands, use chains or adjoint slots.
use super::*;
use crate::ir::portable::{
    Op,
    linear::{FrozenLinear, LinearStep, OpenLinear, Rule},
};
use crate::ir::staging::{encode, logical_type};

#[derive(Debug, Clone)]
pub(super) enum Binding {
    Mask,
    DeviceCopy {
        from: crate::Device,
        to: crate::Device,
    },
    Factor(crate::ir::MatrixFunction),
    Barrier(CustomDerivative),
    Replay(Arc<LinearizedProgram>),
    Loop(crate::ir::loops::Loop),
    Branch(Box<branch::Selection>),
    Index(index::IndexAction),
}

impl Draft {
    pub(super) fn emit(&mut self, op: LinearOp, ty: &TensorSpec) -> Result<()> {
        if self.builder.is_none() {
            self.builder = Some(OpenLinear::new(
                self.specs[..self.inputs]
                    .iter()
                    .map(logical_type)
                    .collect::<Result<_>>()?,
            ));
        }
        let b = self.builder.as_mut().expect("initialized");
        for s in &self.residuals[self.bound..] {
            b.residual(logical_type(s)?);
        }
        self.bound = self.residuals.len();
        let result = logical_type(ty)?;
        let mut call = |binding: Binding, transposed| {
            let id = self.bindings.len();
            self.bindings.push(binding);
            Rule::Call {
                binding: id,
                transposed,
            }
        };
        match op {
            LinearOp::Mask(r, x) => b.append(call(Binding::Mask, false), &[r.1], &[x.1], result),
            LinearOp::DeviceCopy(to, x) => b.append(
                call(
                    Binding::DeviceCopy {
                        from: self.specs[x.1].device.clone(),
                        to,
                    },
                    false,
                ),
                &[],
                &[x.1],
                result,
            ),
            LinearOp::Factor(f, r, x, rev) => {
                b.append(call(Binding::Factor(f), rev), &[r.1], &[x.1], result)
            }
            LinearOp::Barrier(c, rs, x) => b.append(
                call(Binding::Barrier(c), false),
                &rs.iter().map(|r| r.1).collect::<Vec<_>>(),
                &[x.1],
                result,
            ),
            LinearOp::Zero(_) => b.append(Rule::Zero, &[], &[], result),
            LinearOp::Add(a, c) => b.append(Rule::Add, &[], &[a.1, c.1], result),
            LinearOp::Matrix(m, x) => b.append(
                Rule::Matrix {
                    left: m.left,
                    transposed: m.transposed,
                },
                &[m.factor.1],
                &[x.1],
                result,
            ),
            LinearOp::Apply(Action::Scale(r), x) => b.append(Rule::Scale, &[r.1], &[x.1], result),
            LinearOp::Apply(Action::Index(index), x)
                if !index.native_parts().2.device().is_cpu() =>
            {
                b.append(call(Binding::Index(index), false), &[], &[x.1], result)
            }
            LinearOp::Apply(a, x) => {
                b.append(Rule::Unary(encode(&a.primitive())?), &[], &[x.1], result)
            }
            LinearOp::Replay(pair, r, x, reverse) => {
                b.append(call(Binding::Replay(pair), reverse), &[r.1], &[x.1], result)
            }
            LinearOp::Loop(l, rs, x) => b.append(
                call(Binding::Loop(l), false),
                &rs.iter().map(|r| r.1).collect::<Vec<_>>(),
                &[x.1],
                result,
            ),
            LinearOp::Branch(branch, x) => {
                let captures = branch.captures.iter().map(|r| r.1).collect::<Vec<_>>();
                b.append(
                    call(Binding::Branch(branch), false),
                    &captures,
                    &[x.1],
                    result,
                )
            }
        }
        .map_err(crate::ir::staging::compilation)?;
        Ok(())
    }

    pub(super) fn finish(mut self, outputs: Vec<TangentId>) -> Result<VerifiedLinearProgram> {
        for &id in &outputs {
            self.spec(id, self.specs.len())?;
        }
        let mut b = match self.builder.take() {
            Some(b) => b,
            None => OpenLinear::new(
                self.specs[..self.inputs]
                    .iter()
                    .map(logical_type)
                    .collect::<Result<_>>()?,
            ),
        };
        for s in &self.residuals[self.bound..] {
            b.residual(logical_type(s)?);
        }
        let plan = b
            .finish(&outputs.iter().map(|id| id.1).collect::<Vec<_>>())
            .map_err(crate::ir::staging::compilation)?;
        for (step, spec) in plan.steps().iter().zip(&self.specs[self.inputs..]) {
            if step.result != logical_type(spec)? {
                return Err(invalid("result", 0, "inconsistent result specification"));
            }
        }
        self.publish(plan)
    }

    pub(super) fn publish(self, plan: FrozenLinear) -> Result<VerifiedLinearProgram> {
        let lowered = self.lower(&plan)?;
        Ok(VerifiedLinearProgram(Arc::new(Code {
            inputs: self.inputs,
            specs: self.specs,
            residuals: self.residuals,
            bindings: self.bindings,
            plan,
            lowered,
            sparse: Default::default(),
            recovery: None,
            schema: Default::default(),
            transpose: OnceLock::new(),
        })))
    }

    pub(super) fn decode(
        &self,
        step: &LinearStep,
        spec: &TensorSpec,
        bindings: &[Binding],
    ) -> Result<LinearOp> {
        let x = |j: usize| TangentId(self.arena, step.directions[j]);
        let r = |j: usize| ResidualId(self.arena, step.coefficients[j]);
        Ok(match &step.rule {
            Rule::Zero => LinearOp::Zero(spec.clone()),
            Rule::Add => LinearOp::Add(x(0), x(1)),
            Rule::Scale => LinearOp::Apply(Action::Scale(r(0)), x(0)),
            Rule::Matrix { left, transposed } => LinearOp::Matrix(
                matrix::Matrix {
                    factor: r(0),
                    left: *left,
                    transposed: *transposed,
                },
                x(0),
            ),
            Rule::Unary(op) => LinearOp::Apply(
                match op {
                    Op::Index(data) => {
                        Action::Index(crate::ir::staging::attributes::decode_index(data.clone())?)
                    }
                    Op::Neg => Action::Neg,
                    Op::Cast => Action::Cast(self.specs[x(0).1].dtype, spec.dtype),
                    Op::Reshape => Action::Reshape(spec.shape.clone()),
                    Op::Broadcast => Action::Broadcast(spec.shape.clone()),
                    Op::Permute(axes) => Action::Permute(axes.clone()),
                    Op::Sum(axes, keep) => Action::Sum(axes.clone(), *keep),
                    _ => return Err(invalid("linear", 0, "unknown unary action")),
                },
                x(0),
            ),
            Rule::Call {
                binding,
                transposed,
            } => match &bindings[*binding] {
                Binding::DeviceCopy { from, to } => {
                    LinearOp::DeviceCopy(if *transposed { from } else { to }.clone(), x(0))
                }
                Binding::Mask => LinearOp::Mask(r(0), x(0)),
                Binding::Factor(f) => LinearOp::Factor(*f, r(0), x(0), *transposed),
                Binding::Barrier(c) => LinearOp::Barrier(
                    c.clone(),
                    (0..step.coefficients.len()).map(r).collect(),
                    x(0),
                ),
                Binding::Index(index) => LinearOp::Apply(
                    Action::Index(if *transposed {
                        index.transpose()
                    } else {
                        index.clone()
                    }),
                    x(0),
                ),
                Binding::Replay(pair) => LinearOp::Replay(pair.clone(), r(0), x(0), *transposed),
                Binding::Loop(l) => {
                    let mut l = l.clone();
                    l.info.transpose ^= *transposed;
                    LinearOp::Loop(l, (0..step.coefficients.len()).map(r).collect(), x(0))
                }
                Binding::Branch(branch) => {
                    let mut b = if *transposed {
                        Box::new(branch.adjoint(self)?)
                    } else {
                        branch.clone()
                    };
                    b.captures = (0..step.coefficients.len()).map(r).collect();
                    LinearOp::Branch(b, x(0))
                }
            },
        })
    }
}

impl VerifiedLinearProgram {
    pub(in crate::ir) fn text(&self) -> Result<String> {
        Ok(self
            .0
            .plan
            .thaw()
            .map_err(crate::ir::staging::compilation)?
            .text())
    }
    pub fn residual_uses(&self) -> Vec<Vec<usize>> {
        let uses = self.coefficient_uses();
        if let Some(recovery) = &self.0.recovery {
            return super::remat::forwarded_uses(recovery, uses);
        }
        uses
    }
    pub(in crate::ir) fn coefficient_uses(&self) -> Vec<Vec<usize>> {
        let mut uses = vec![vec![]; self.0.residuals.len()];
        for (i, s) in self.0.plan.steps().iter().enumerate() {
            for &r in &s.coefficients {
                uses[r].push(i)
            }
        }
        uses
    }
    pub fn instructions(&self) -> Vec<&'static str> {
        self.0
            .plan
            .steps()
            .iter()
            .map(|s| match &s.rule {
                Rule::Zero => "zero",
                Rule::Add => "add",
                Rule::Scale => "scale",
                Rule::Matrix { left: true, .. } => "left_matmul",
                Rule::Matrix { .. } => "right_matmul",
                Rule::Unary(op) => match op {
                    Op::Index(data) => match (data.map.select, data.map.transpose) {
                        (true, false) => "index_select",
                        (false, false) => "gather",
                        (true, true) => "index_add",
                        (false, true) => "scatter_add",
                    },
                    Op::Neg => "neg",
                    Op::Cast => "cast",
                    Op::Reshape => "reshape",
                    Op::Broadcast => "broadcast",
                    Op::Sum(..) => "sum",
                    Op::Permute(_) => "permute",
                    _ => unreachable!(),
                },
                Rule::Call {
                    binding,
                    transposed,
                } => match &self.0.bindings[*binding] {
                    Binding::DeviceCopy { .. } => "device_copy",
                    Binding::Mask => "where_cond",
                    Binding::Factor(f) => f.name(),
                    Binding::Barrier(_) => "first_order_only",
                    Binding::Index(a) => {
                        if *transposed {
                            a.transpose().name()
                        } else {
                            a.name()
                        }
                    }
                    Binding::Replay(_) => "checkpoint",
                    Binding::Loop(l) => l.name(),
                    Binding::Branch(_) => "branch",
                },
            })
            .collect()
    }
}
