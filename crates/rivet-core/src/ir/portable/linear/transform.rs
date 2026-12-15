//! Reverse a checked linear region or lower it to ordinary tensor operations.
use super::*;
use pliron::linked_list::ContainsLinkedList;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Rule {
    Call { binding: usize, transposed: bool },
    Zero,
    Add,
    Scale,
    Matrix { left: bool, transposed: bool },
    Unary(Op),
}

pub(super) fn rule(ctx: &Context, ptr: Ptr<Operation>) -> Result<Rule> {
    let is = |id| Operation::get_opid(ptr, ctx) == id;
    let op = ptr.deref(ctx);
    let attrs = &op.attributes;
    let axes = || {
        attrs
            .get::<Axes>(&ident!("axes"))
            .ok_or_else(|| invalid("missing axes"))
    };
    if is(Call::get_opid_static()) {
        let b = attrs
            .get::<Binding>(&ident!("binding"))
            .ok_or_else(|| invalid("missing call binding"))?;
        return Ok(Rule::Call {
            binding: b.binding,
            transposed: b.transposed,
        });
    }
    if is(Zero::get_opid_static()) {
        return Ok(Rule::Zero);
    }
    if is(Add::get_opid_static()) {
        return Ok(Rule::Add);
    }
    if is(Scale::get_opid_static()) {
        return Ok(Rule::Scale);
    }
    let left = is(Left::get_opid_static());
    if left || is(Right::get_opid_static()) {
        let transposed = attrs
            .get::<Transposed>(&ident!("transposed"))
            .ok_or_else(|| invalid("missing matrix orientation"))?
            .0;
        return Ok(Rule::Matrix { left, transposed });
    }
    let action = if is(Neg::get_opid_static()) {
        Op::Neg
    } else if is(Cast::get_opid_static()) {
        Op::Cast
    } else if is(Reshape::get_opid_static()) {
        Op::Reshape
    } else if is(Broadcast::get_opid_static()) {
        Op::Broadcast
    } else if is(Permute::get_opid_static()) {
        Op::Permute(axes()?.dims.clone())
    } else if is(Reduce::get_opid_static()) {
        Op::Sum(axes()?.dims.clone(), axes()?.keep)
    } else if is(Gather::get_opid_static()) || is(Scatter::get_opid_static()) {
        let data = IndexData::decode(attrs)?;
        if data.map.transpose != is(Scatter::get_opid_static()) {
            return Err(invalid("index operation and orientation disagree"));
        }
        Op::Index(data)
    } else {
        return Err(invalid("missing transpose rule"));
    };
    Ok(Rule::Unary(action))
}

impl LinearBuilder {
    fn adjoint(&mut self, action: Op, mut g: Direction, input: TensorType) -> Result<Direction> {
        let shape = match &action {
            Op::Neg | Op::Cast => return self.apply(action, g, input),
            Op::Index(data) => {
                let mut index = data.clone();
                index.map.transpose = !index.map.transpose;
                return self.apply(Op::Index(index), g, input);
            }
            Op::Reshape => ShapeAction::Reshape,
            Op::Permute(axes) => ShapeAction::Permute(axes),
            Op::Sum(axes, keep) => ShapeAction::Reduce(axes, *keep),
            Op::Broadcast => ShapeAction::Broadcast,
            _ => return Err(invalid("nonlinear action")),
        };
        shape_adjoint(
            &input.dims,
            &self.direction_type(g)?.dims,
            shape,
            |term, dims| {
                let op = match term {
                    ShapeAction::Reshape => Op::Reshape,
                    ShapeAction::Permute(axes) => Op::Permute(axes.to_vec()),
                    ShapeAction::Reduce(axes, keep) => Op::Sum(axes.to_vec(), keep),
                    ShapeAction::Broadcast => Op::Broadcast,
                };
                g = self.apply(
                    op,
                    g,
                    TensorType {
                        dims: dims.to_vec(),
                        element: input.element,
                    },
                )?;
                Ok::<_, IrError>(())
            },
        )?;
        Ok(g)
    }

    fn accumulate(
        &mut self,
        slots: &mut HashMap<Value, Direction>,
        key: Value,
        term: Direction,
    ) -> Result<()> {
        let sum = match slots.get(&key) {
            Some(&prev) => self.add(prev, term)?,
            None => term,
        };
        slots.insert(key, sum);
        Ok(())
    }
}

impl VerifiedLinearFunction {
    pub fn text(&self) -> String {
        self.function.text()
    }
    pub fn residuals(&self) -> &[TensorType] {
        &self.residuals
    }
    pub fn inputs(&self) -> &[TensorType] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[TensorType] {
        &self.outputs
    }

    pub fn transpose(&self) -> Result<Self> {
        let ctx = &self.function.ctx;
        let block = self.function.entry().deref(ctx);
        let mut ops: Vec<_> = block.iter(ctx).collect();
        let ret = ops.pop().ok_or_else(|| invalid("missing return"))?;
        let mut b = LinearBuilder::new(
            self.residuals.clone(),
            self.outputs.clone(),
            self.inputs.clone(),
        );
        let mut slots = HashMap::new();
        let coefficients: HashMap<_, _> = block
            .arguments()
            .take(self.residuals.len())
            .enumerate()
            .map(|(i, v)| (v, i))
            .collect();
        for (i, value) in ret.deref(ctx).operands().enumerate() {
            b.accumulate(&mut slots, value, b.direction(i)?)?;
        }
        for ptr in ops.into_iter().rev() {
            let op = ptr.deref(ctx);
            let Some(g) = slots.remove(&op.get_result(0)) else {
                continue;
            };
            match rule(ctx, ptr)? {
                Rule::Call {
                    binding,
                    transposed,
                } => {
                    let x = op
                        .operands()
                        .last()
                        .ok_or_else(|| invalid("missing direction"))?;
                    let rs = op
                        .operands()
                        .take(op.get_num_operands() - 1)
                        .map(|v| coefficients[&v])
                        .collect::<Vec<_>>();
                    let term = b.call(binding, !transposed, &rs, g, spec(ctx, x.get_type(ctx))?)?;
                    b.accumulate(&mut slots, x, term)?;
                }
                Rule::Zero => {}
                Rule::Add => {
                    for arg in op.operands() {
                        b.accumulate(&mut slots, arg, g)?;
                    }
                }
                Rule::Unary(action) => {
                    let x = op.get_operand(0);
                    let term = b.adjoint(action, g, spec(ctx, x.get_type(ctx))?)?;
                    b.accumulate(&mut slots, x, term)?;
                }
                action => {
                    let r = b.residual(coefficients[&op.get_operand(0)])?;
                    let term = match action {
                        Rule::Scale => b.scale(r, g)?,
                        Rule::Matrix { left, transposed } => b.matmul(r, g, left, !transposed)?,
                        _ => unreachable!(),
                    };
                    b.accumulate(&mut slots, op.get_operand(1), term)?;
                }
            }
        }
        let mut outputs = Vec::new();
        for (value, ty) in block
            .arguments()
            .skip(self.residuals.len())
            .zip(&self.inputs)
        {
            outputs.push(match slots.remove(&value) {
                Some(v) => v,
                None => b.zero(ty.clone())?,
            });
        }
        b.finish(&outputs)
    }

    /// Arguments are the read-only residual prefix followed by directions.
    pub fn lower(&self) -> Result<Function> {
        let plan = FrozenLinear::read(
            &self.function,
            self.residuals.clone(),
            self.inputs.clone(),
            false,
        )?;
        let mut b = Builder::new(
            self.residuals.iter().chain(&self.inputs).cloned().collect(),
            self.outputs.clone(),
        );
        let outputs = plan.lower_into(|i, op, args| match op {
            Lowered::Tensor(op, ty) => b.push(i, op, args, ty),
            Lowered::Call(_) => Err(invalid("bound linear call requires its host lowering")),
        })?;
        b.finish(&outputs)
    }
}

impl Function {
    /// Check an imported linear function against the residual prefix supplied
    /// by its primal signature. Rebuild through the same typed rules as AD.
    pub fn verify_linear(&self, residuals: &[TensorType]) -> Result<VerifiedLinearFunction> {
        use crate::ir::portable::dialect::ReturnOp;
        use pliron::builtin::{
            ops::FuncOp, type_interfaces::FunctionTypeInterface, types::FunctionType,
        };
        let ctx = &self.ctx;
        let block = self.entry().deref(ctx);
        let func = Operation::get_op::<FuncOp>(self.root, ctx)
            .ok_or_else(|| invalid("expected function"))?;
        let ty = func.get_type(ctx).deref(ctx);
        let signature = ty
            .downcast_ref::<FunctionType>()
            .ok_or_else(|| invalid("invalid function signature"))?;
        if !block
            .arguments()
            .map(|a| a.get_type(ctx))
            .eq(signature.arg_types())
        {
            return Err(invalid("entry signature mismatch"));
        }
        let arguments = block
            .arguments()
            .map(|v| spec(ctx, v.get_type(ctx)))
            .collect::<Result<Vec<_>>>()?;
        let inputs = arguments
            .strip_prefix(residuals)
            .ok_or_else(|| invalid("residual signature mismatch"))?;
        let outputs = signature
            .res_types()
            .into_iter()
            .map(|t| spec(ctx, t))
            .collect::<Result<Vec<_>>>()?;
        let mut builder = LinearBuilder::new(residuals.to_vec(), inputs.to_vec(), outputs);
        let mut coefficients = HashMap::new();
        let mut directions = HashMap::new();
        for (i, value) in block.arguments().enumerate() {
            if i < residuals.len() {
                coefficients.insert(value, builder.residual(i)?);
            } else {
                directions.insert(value, builder.direction(i - residuals.len())?);
            }
        }
        for ptr in block.iter(ctx) {
            let op = ptr.deref(ctx);
            let direction = |value: Value| {
                directions
                    .get(&value)
                    .copied()
                    .ok_or_else(|| invalid("expected a direction"))
            };
            if Operation::get_op::<ReturnOp>(ptr, ctx).is_some() {
                let roots = op.operands().map(direction).collect::<Result<Vec<_>>>()?;
                return builder.finish(&roots);
            }
            let rule = rule(ctx, ptr)?;
            let result = op.get_result(0);
            let expected = spec(ctx, result.get_type(ctx))?;
            let coefficient = || {
                coefficients
                    .get(&op.get_operand(0))
                    .copied()
                    .ok_or_else(|| invalid("expected a residual coefficient"))
            };
            let produced = match rule {
                Rule::Call { .. } => return Err(invalid("untrusted linear call")),
                Rule::Zero => builder.zero(expected.clone())?,
                Rule::Add => {
                    builder.add(direction(op.get_operand(0))?, direction(op.get_operand(1))?)?
                }
                Rule::Scale => builder.scale(coefficient()?, direction(op.get_operand(1))?)?,
                Rule::Matrix { left, transposed } => builder.matmul(
                    coefficient()?,
                    direction(op.get_operand(1))?,
                    left,
                    transposed,
                )?,
                Rule::Unary(action) => {
                    builder.apply(action, direction(op.get_operand(0))?, expected.clone())?
                }
            };
            if builder.direction_type(produced)? != expected {
                return Err(invalid("wrong linear result signature"));
            }
            directions.insert(result, produced);
        }
        Err(invalid("missing linear return"))
    }
}
