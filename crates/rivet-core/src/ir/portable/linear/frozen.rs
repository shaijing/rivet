//! Frozen linear definitions use separate namespaces for coefficients and directions.
//! Only the typed builder and verified functions produce these snapshots.
use super::{
    transform::{Rule, rule},
    *,
};
use pliron::{basic_block::BasicBlock, linked_list::ContainsLinkedList};
use std::collections::HashMap;

#[derive(Debug)]
pub struct LinearStep {
    pub rule: Rule,
    pub coefficients: Vec<usize>,
    pub directions: Vec<usize>,
    pub result: TensorType,
}

#[derive(Debug)]
pub struct FrozenLinear {
    residuals: Vec<TensorType>,
    inputs: Vec<TensorType>,
    steps: Vec<LinearStep>,
    returns: Vec<usize>,
}
/// The host resolves bound calls. Ordinary tensor operations share one
/// lowering regardless of the target's storage or runtime bindings.
pub enum Lowered<'a> {
    Tensor(Op, TensorType),
    Call(&'a LinearStep),
}
impl FrozenLinear {
    pub fn lower_into<E>(
        &self,
        mut emit: impl FnMut(usize, Lowered<'_>, &[usize]) -> std::result::Result<usize, E>,
    ) -> std::result::Result<Vec<usize>, E> {
        let active = vec![true; self.inputs.len()];
        let mut ids = self.lower_directions(&active, &mut emit)?;
        let mut returns = Vec::with_capacity(self.returns.len());
        for &id in &self.returns {
            if let Some(value) = ids[id] {
                returns.push(value);
                continue;
            }
            // A dense caller needs a material result. All symbolic zeros
            // inside the graph have already disappeared.
            let i = id - self.inputs.len();
            let ty = &self.steps[i].result;
            let scalar = TensorType {
                element: ty.element,
                dims: vec![],
            };
            let zero = emit(i, Lowered::Tensor(Op::Scalar(0), scalar), &[])?;
            let value = if ty.dims.is_empty() {
                zero
            } else {
                emit(i, Lowered::Tensor(Op::Broadcast, ty.clone()), &[zero])?
            };
            ids[id] = Some(value);
            returns.push(value);
        }
        Ok(returns)
    }

    /// Compact active directions follow the coefficient prefix. None denotes
    /// the exact additive identity in the corresponding return type.
    pub fn lower_symbolic<E>(
        &self,
        active: &[bool],
        error: impl FnOnce(crate::ir::portable::IrError) -> E,
        mut emit: impl FnMut(usize, Lowered<'_>, &[usize]) -> std::result::Result<usize, E>,
    ) -> std::result::Result<Vec<Option<usize>>, E> {
        if active.len() != self.inputs.len() {
            return Err(error(invalid("wrong direction mask length")));
        }
        let ids = self.lower_directions(active, &mut emit)?;
        Ok(self.returns.iter().map(|&id| ids[id]).collect())
    }

    fn lower_directions<E>(
        &self,
        active: &[bool],
        emit: &mut impl FnMut(usize, Lowered<'_>, &[usize]) -> std::result::Result<usize, E>,
    ) -> std::result::Result<Vec<Option<usize>>, E> {
        let mut next = self.residuals.len();
        let mut ids = active
            .iter()
            .map(|&v| {
                v.then(|| {
                    let id = next;
                    next += 1;
                    id
                })
            })
            .collect::<Vec<_>>();
        for (i, step) in self.steps.iter().enumerate() {
            // Every checked rule except addition is homogeneous in a
            // single direction. Coefficients do not affect activity.
            if matches!(step.rule, Rule::Zero)
                || step.directions.iter().any(|&id| ids[id].is_none())
            {
                let forwarded = if matches!(step.rule, Rule::Add) {
                    step.directions.iter().find_map(|&id| ids[id])
                } else {
                    None
                };
                ids.push(forwarded);
                continue;
            }
            let mut args = step
                .coefficients
                .iter()
                .copied()
                .chain(
                    step.directions
                        .iter()
                        .map(|&id| ids[id].expect("active direction")),
                )
                .collect::<Vec<_>>();
            let op = match &step.rule {
                Rule::Call { .. } => {
                    ids.push(Some(emit(i, Lowered::Call(step), &args)?));
                    continue;
                }
                Rule::Zero => unreachable!("symbolic zero"),
                Rule::Add => Op::Add,
                Rule::Scale => Op::Mul,
                Rule::Unary(op) => op.clone(),
                Rule::Matrix { left, transposed } => {
                    let mut t = self.residuals[args[0]].clone();
                    let rank = t.dims.len();
                    if rank == 1 {
                        if left != transposed {
                            t.dims.insert(0, 1)
                        } else {
                            t.dims.push(1)
                        }
                        args[0] = emit(i, Lowered::Tensor(Op::Reshape, t), &args[..1])?;
                    } else if *transposed {
                        let mut axes = (0..rank).collect::<Vec<_>>();
                        axes.swap(rank - 1, rank - 2);
                        t.dims.swap(rank - 1, rank - 2);
                        args[0] = emit(i, Lowered::Tensor(Op::Permute(axes), t), &args[..1])?;
                    }
                    if !left {
                        args.swap(0, 1);
                    }
                    Op::Matmul
                }
            };
            ids.push(Some(emit(
                i,
                Lowered::Tensor(op, step.result.clone()),
                &args,
            )?));
        }
        Ok(ids)
    }

    pub fn steps(&self) -> &[LinearStep] {
        &self.steps
    }
    pub fn returns(&self) -> &[usize] {
        &self.returns
    }
    pub(super) fn read(
        f: &Function,
        residuals: Vec<TensorType>,
        inputs: Vec<TensorType>,
        late: bool,
    ) -> Result<Self> {
        let ctx = &f.ctx;
        let block = f.entry().deref(ctx);
        let mut ds = HashMap::new();
        let mut rs = HashMap::new();
        for (i, v) in block.arguments().enumerate() {
            if late {
                if i < inputs.len() {
                    ds.insert(v, i);
                } else {
                    rs.insert(v, i - inputs.len());
                }
            } else if i < residuals.len() {
                rs.insert(v, i);
            } else {
                ds.insert(v, i - residuals.len());
            }
        }
        let mut steps = vec![];
        for ptr in block.iter(ctx) {
            let op = ptr.deref(ctx);
            if Operation::get_op::<crate::ir::portable::dialect::ReturnOp>(ptr, ctx).is_some() {
                let returns = op
                    .operands()
                    .map(|v| {
                        ds.get(&v)
                            .copied()
                            .ok_or_else(|| invalid("expected linear return"))
                    })
                    .collect::<Result<_>>()?;
                return Ok(Self {
                    residuals,
                    inputs,
                    steps,
                    returns,
                });
            }
            let rule = rule(ctx, ptr)?;
            let mut coefficients = vec![];
            let mut directions = vec![];
            for v in op.operands() {
                if let Some(&i) = rs.get(&v) {
                    coefficients.push(i)
                } else {
                    directions.push(*ds.get(&v).ok_or_else(|| invalid("unknown direction"))?)
                }
            }
            let result = op.get_result(0);
            ds.insert(result, inputs.len() + steps.len());
            steps.push(LinearStep {
                rule,
                coefficients,
                directions,
                result: spec(ctx, result.get_type(ctx))?,
            });
        }
        Err(invalid("missing return"))
    }
    pub fn thaw(&self) -> Result<VerifiedLinearFunction> {
        let ty = |i: usize| {
            if i < self.inputs.len() {
                self.inputs[i].clone()
            } else {
                self.steps[i - self.inputs.len()].result.clone()
            }
        };
        let mut b = LinearBuilder::new(
            self.residuals.clone(),
            self.inputs.clone(),
            self.returns.iter().copied().map(ty).collect(),
        );
        for step in &self.steps {
            b.append(
                &step.rule,
                &step.coefficients,
                &step.directions,
                step.result.clone(),
            )?;
        }
        let roots = self
            .returns
            .iter()
            .map(|&i| b.value(i))
            .collect::<Result<Vec<_>>>()?;
        b.finish(&roots)
    }
}
impl VerifiedLinearFunction {
    pub fn freeze(self) -> Result<FrozenLinear> {
        FrozenLinear::read(&self.function, self.residuals, self.inputs, false)
    }
}

/// An open function discovers its residual arguments while emitting directions.
pub struct OpenLinear(LinearBuilder);
impl OpenLinear {
    pub fn new(inputs: Vec<TensorType>) -> Self {
        let mut b = LinearBuilder::new(vec![], inputs, vec![]);
        b.late = true;
        Self(b)
    }
    pub fn residual(&mut self, ty: TensorType) {
        let b = &mut self.0;
        let block = b.builder.function.entry();
        let ctx = &mut b.builder.function.ctx;
        let handle = tensor_type(ctx, ty.clone());
        // Keep residuals in the block suffix. Inserting into a prefix here
        // would renumber existing arguments and shift every direction.
        BasicBlock::push_argument(block, ctx, handle);
        b.residuals.push(ty);
    }
    pub fn append(
        &mut self,
        rule: Rule,
        rs: &[usize],
        ds: &[usize],
        result: TensorType,
    ) -> Result<()> {
        self.0.append(&rule, rs, ds, result)
    }
    pub fn finish(self, returns: &[usize]) -> Result<FrozenLinear> {
        let b = self.0;
        let roots = returns
            .iter()
            .map(|&i| b.value(i).map(|_| i))
            .collect::<Result<Vec<_>>>()?;
        FrozenLinear::read(
            &b.builder.finish_inferred(&roots)?,
            b.residuals,
            b.inputs,
            true,
        )
    }
}

impl LinearBuilder {
    fn value(&self, i: usize) -> Result<Direction> {
        let offset = if self.late { 0 } else { self.residuals.len() };
        self.builder
            .values
            .get(
                offset
                    .checked_add(i)
                    .ok_or_else(|| invalid("invalid direction"))?,
            )
            .copied()
            .map(|v| Direction(self.owner, v))
            .ok_or_else(|| invalid("undefined direction"))
    }
    fn append(&mut self, rule: &Rule, rs: &[usize], ds: &[usize], ty: TensorType) -> Result<()> {
        let value = match (rule, rs, ds) {
            (Rule::Zero, [], []) => self.zero(ty.clone())?,
            (Rule::Add, [], [a, b]) => self.add(self.value(*a)?, self.value(*b)?)?,
            (Rule::Scale, [r], [x]) => self.scale(self.residual(*r)?, self.value(*x)?)?,
            (Rule::Matrix { left, transposed }, [r], [x]) => {
                self.matmul(self.residual(*r)?, self.value(*x)?, *left, *transposed)?
            }
            (Rule::Unary(op), [], [x]) => self.apply(op.clone(), self.value(*x)?, ty.clone())?,
            (
                Rule::Call {
                    binding,
                    transposed,
                },
                _,
                [x],
            ) => self.call(*binding, *transposed, rs, self.value(*x)?, ty.clone())?,
            _ => return Err(invalid("invalid linear operands")),
        };
        if self.direction_type(value)? != ty {
            self.builder.values.pop();
            Operation::erase(
                value.1.defining_op().expect("new linear definition"),
                &mut self.builder.function.ctx,
            );
            return Err(invalid("wrong linear result"));
        }
        Ok(())
    }
    pub(super) fn call(
        &mut self,
        binding: usize,
        transposed: bool,
        rs: &[usize],
        x: Direction,
        ty: TensorType,
    ) -> Result<Direction> {
        self.direction_type(x)?;
        let mut args = rs
            .iter()
            .map(|&i| self.residual(i).map(|r| r.1))
            .collect::<Result<Vec<_>>>()?;
        args.push(x.1);
        let y = self.emit::<Call>(args, ty, None)?;
        let op = y.1.defining_op().expect("linear call");
        op.deref_mut(&self.builder.function.ctx).attributes.set(
            ident!("binding"),
            Binding {
                binding,
                transposed,
            },
        );
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ty(n: usize) -> TensorType {
        TensorType {
            dims: vec![n],
            element: crate::ir::portable::Element::F64,
        }
    }

    #[test]
    fn late_residuals_preserve_prior_operand_identity() -> Result<()> {
        fn shared<T: Send + Sync>() {}
        shared::<FrozenLinear>();
        let mut b = OpenLinear::new(vec![ty(3)]);
        b.append(Rule::Unary(Op::Neg), &[], &[0], ty(3))?;
        b.residual(ty(3));
        b.append(Rule::Scale, &[0], &[1], ty(3))?;
        b.residual(ty(1));
        b.append(Rule::Scale, &[1], &[2], ty(3))?;
        let plan = b.finish(&[3, 3, 0])?;
        assert_eq!(plan.returns(), [3, 3, 0]);
        assert_eq!(plan.steps()[1].coefficients, [0]);
        assert_eq!(plan.steps()[2].coefficients, [1]);
        let restored = plan.thaw()?;
        let double = restored.transpose()?.freeze()?.thaw()?.transpose()?;
        assert_eq!(double.inputs(), restored.inputs());
        assert_eq!(double.outputs(), restored.outputs());
        assert_eq!(double.residuals(), restored.residuals());
        double.lower()?.freeze()?;
        Ok(())
    }
    #[test]
    fn symbolic_matrix_and_add_lower_without_emitting_zero_or_product() -> Result<()> {
        let mut matrix = ty(4096);
        matrix.dims.push(4096);
        let mut builder = OpenLinear::new(vec![matrix.clone(), matrix.clone()]);
        builder.residual(matrix.clone());
        builder.append(
            Rule::Matrix {
                left: true,
                transposed: false,
            },
            &[0],
            &[0],
            matrix.clone(),
        )?;
        builder.append(Rule::Add, &[], &[2, 1], matrix.clone())?;
        builder.append(Rule::Zero, &[], &[], matrix.clone())?;
        builder.append(
            Rule::Matrix {
                left: false,
                transposed: true,
            },
            &[0],
            &[4],
            matrix,
        )?;
        let plan = builder.finish(&[2, 3, 5, 3])?;
        let ids = plan.lower_symbolic(
            &[false, true],
            |e| e,
            |_, _, _| panic!("inactive operation reached emission"),
        )?;
        assert_eq!(ids, [None, Some(1), None, Some(1)]);
        assert!(
            plan.lower_symbolic(&[true], |e| e, |_, _, _| panic!("invalid mask"))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn invalid_append_is_atomic_and_unbound_calls_cannot_execute() -> Result<()> {
        let mut b = OpenLinear::new(vec![ty(2)]);
        assert!(b.append(Rule::Add, &[], &[0, 0], ty(3)).is_err());
        assert!(b.append(Rule::Scale, &[0], &[0], ty(2)).is_err());
        assert!(b.append(Rule::Unary(Op::Sin), &[], &[0], ty(2)).is_err());
        b.append(
            Rule::Call {
                binding: 4,
                transposed: false,
            },
            &[],
            &[0],
            ty(3),
        )?;
        let plan = b.finish(&[1])?;
        assert_eq!(plan.steps().len(), 1);
        let call = plan.thaw()?;
        assert!(call.lower().is_err());
        assert!(Function::parse(&call.text())?.verify_linear(&[]).is_err());
        let reverse = call.transpose()?.freeze()?;
        assert!(matches!(
            reverse.steps()[0].rule,
            Rule::Call {
                binding: 4,
                transposed: true
            }
        ));
        Ok(())
    }
}
