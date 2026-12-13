use super::{Action, Draft, LinearMap, LinearOp, Primitive, Program, TangentId, invalid};
use crate::{Result, Tensor};
use std::collections::HashMap;

#[derive(Clone)]
enum Role {
    Direction(TangentId),
    Coefficient(Tensor),
}

impl Program {
    /// Check every operand before interpreting a general SSA graph.
    /// The definition index is implicit in the append-only arena.
    pub fn validate(&self) -> Result<()> {
        let n = self.body.inputs.len();
        let mut uses = vec![0; n + self.body.steps.len()];
        for (i, step) in self.body.steps.iter().enumerate() {
            let mut inputs = Vec::with_capacity(step.args.len());
            for &arg in &step.args {
                if arg >= n + i {
                    return Err(invalid(step.op.name(), i, "operand must precede its use"));
                }
                uses[arg] += 1;
                inputs.push(self.spec(arg));
            }
            let inferred = step
                .op
                .infer(&inputs)
                .map_err(|e| invalid(step.op.name(), i, e))?;
            if inferred != step.spec {
                return Err(invalid(
                    step.op.name(),
                    i,
                    format!("expected {inferred:?}, got {:?}", step.spec),
                ));
            }
        }
        for &id in &self.body.outputs {
            let used = uses
                .get_mut(id)
                .ok_or_else(|| invalid("return", id, "undefined value"))?;
            *used += 1;
        }
        if uses != self.body.uses {
            return Err(invalid("uses", 0, "inconsistent liveness table"));
        }
        Ok(())
    }

    /// Certify a homogeneous function of its inputs. Constants may occur
    /// only as coefficients. No probe at a numerical point establishes this.
    pub fn verify_linear(&self) -> Result<LinearMap> {
        use Primitive::*;
        use Role::*;
        self.validate()?;
        let mut builder = Draft::new(&self.body.inputs);
        let mut values = (0..self.body.inputs.len())
            .map(|i| Direction(builder.input(i)))
            .collect::<Vec<_>>();
        let mut saved = Vec::new();
        let mut slots = HashMap::new();
        for (i, step) in self.body.steps.iter().enumerate() {
            let args = step.args.iter().map(|&id| &values[id]).collect::<Vec<_>>();
            if let Some(constants) = args
                .iter()
                .map(|v| match v {
                    Coefficient(c) => Some(c),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
            {
                values.push(Coefficient(step.op.execute(&constants)?));
                continue;
            }
            let reject = |why| invalid(step.op.name(), i, why);
            let shape = &step.spec.shape;
            let out = match (&step.op, args.as_slice()) {
                (Add | Sub, [Direction(a), Direction(b)]) => {
                    let left = builder.expand(*a, shape)?;
                    let mut right = builder.expand(*b, shape)?;
                    if matches!(step.op, Sub) {
                        right = builder.apply(Action::Neg, right)?;
                    }
                    builder.push(LinearOp::Add(left, right))?
                }
                (IndexedAdd(index), [Direction(base), Direction(source)]) => {
                    let contribution = builder.apply(Action::Index(index.clone()), *source)?;
                    builder.push(LinearOp::Add(*base, contribution))?
                }
                (Add | Sub | IndexedAdd(_), _) => {
                    return Err(reject("affine offset is not a direction"));
                }
                (Mul | Matmul, [Direction(x), Coefficient(c)] | [Coefficient(c), Direction(x)]) => {
                    let r = *slots.entry(c.id()).or_insert_with(|| {
                        saved.push(c.clone());
                        builder.residual(super::TensorSpec::of(c))
                    });
                    if matches!(step.op, Matmul) {
                        builder.matrix(*x, r, matches!(args[0], Coefficient(_)), shape)?
                    } else {
                        let d = builder.expand(*x, shape)?;
                        builder.apply(Action::Scale(r), d)?
                    }
                }
                (Mul | Matmul, _) => return Err(reject("product of two directions")),
                (op, [Direction(x)]) => {
                    let action = match op {
                        Cast(dtype) => Action::Cast(self.spec(step.args[0]).dtype, *dtype),
                        Neg => Action::Neg,
                        Index(index) => Action::Index(index.clone()),
                        Broadcast(s) => Action::Broadcast(s.clone()),
                        Reshape(s) => Action::Reshape(s.clone()),
                        Permute(p) => Action::Permute(p.clone()),
                        Sum(a, k) => Action::Sum(a.clone(), *k),
                        _ => return Err(reject("operation is not certified linear")),
                    };
                    builder.apply(action, *x)?
                }
                _ => return Err(reject("operation is not certified linear")),
            };
            values.push(Direction(out));
        }
        let outputs = self
            .body
            .outputs
            .iter()
            .map(|&id| match values[id] {
                Direction(v) => Ok(v),
                Coefficient(_) => Err(invalid(
                    "return",
                    id,
                    "constant return has no certified direction",
                )),
            })
            .collect::<Result<_>>()?;
        builder.finish(outputs)?.bind(&saved)
    }
}
