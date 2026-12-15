use super::{Action, Draft, LinearMap, LinearOp, Primitive, Program, TangentId, invalid};
use crate::{Result, Tensor};
use std::collections::HashMap;

#[derive(Clone)]
enum Role {
    Direction(TangentId),
    Coefficient(Tensor),
}

impl Program {
    /// Re-verify a fresh Pliron context without inspecting runtime values.
    pub fn validate(&self) -> Result<()> {
        crate::ir::Trace::copy_of(self)?
            .finish_function(self.outputs())
            .map(drop)
    }

    /// Certify a homogeneous function of its inputs. Constants may occur
    /// only as coefficients. No probe at a numerical point establishes this.
    pub fn verify_linear(&self) -> Result<LinearMap> {
        if self.inputs().iter().any(|s| s.dtype.is_int()) {
            return Err(invalid(
                "verify_linear",
                0,
                "discrete values have Float0 tangents",
            ));
        }
        use Primitive::*;
        use Role::*;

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
            if step.spec.dtype.is_int() {
                return Err(reject("discrete result has a Float0 tangent"));
            }
            let shape = &step.spec.shape;
            let out = match (&step.op, args.as_slice()) {
                (Loop(l), [Direction(_), ..]) if l.fixed() && l.info.input.is_none() => {
                    // Prove the recurrence homogeneous once, with the index
                    // and shared coefficients before the direction arguments.
                    let body = &l.regions[0];
                    let (known, active): (Vec<_>, Vec<_>) = (0..args.len()).partition(|&j| {
                        matches!(args[j], Coefficient(_)) || (l.info.counted && j == 1)
                    });
                    let outputs = &body.outputs()[..if l.info.history { 2 } else { 1 }];
                    let live = body.live_values(outputs, true, |_| false);
                    let step_body =
                        body.subprogram(known.iter().chain(&active).copied(), &live, outputs)?;
                    super::custom::homogeneous(&step_body, known.len())?;
                    let mut rs = vec![];
                    for (&id, role) in step.args.iter().zip(args.iter()) {
                        let spec = self.spec(id);
                        saved.push(match role {
                            Coefficient(t) => t.clone(),
                            Direction(_) => Tensor::zeros((), spec.dtype, &spec.device)?
                                .broadcast_as(&spec.shape)?,
                        });
                        rs.push(builder.residual(spec.clone()));
                    }
                    let mut result = None;
                    for j in active {
                        let Direction(x) = args[j] else {
                            unreachable!()
                        };
                        let term =
                            builder.push(LinearOp::Loop(l.linear_block(j), rs.clone(), *x))?;
                        builder.add(&mut result, term)?;
                    }
                    result.expect("active carry")
                }
                (Copy | Contiguous | ForceContiguous, [Direction(x)]) => *x,
                (DeviceCopy(target), [Direction(x)]) => {
                    builder.push(LinearOp::DeviceCopy(target.clone(), *x))?
                }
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
