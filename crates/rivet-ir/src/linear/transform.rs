//! Reverse a checked linear region or lower it to ordinary tensor operations.
use super::*;
use pliron::linked_list::ContainsLinkedList;
use std::collections::HashMap;

enum Rule {
    Zero,
    Add,
    Scale,
    Matrix { left: bool, transposed: bool },
    Unary(Op),
}

fn rule(ctx: &Context, ptr: Ptr<Operation>) -> Result<Rule> {
    let is = |id| Operation::get_opid(ptr, ctx) == id;
    let op = ptr.deref(ctx);
    let attrs = &op.attributes;
    let axes = || {
        attrs
            .get::<Axes>(&ident!("axes"))
            .ok_or_else(|| invalid("missing axes"))
    };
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
        match action {
            Op::Neg | Op::Cast | Op::Reshape => self.apply(action, g, input),
            Op::Index(mut data) => {
                data.map.transpose = !data.map.transpose;
                self.apply(Op::Index(data), g, input)
            }
            Op::Permute(axes) => {
                let mut inverse = vec![0; axes.len()];
                for (i, axis) in axes.into_iter().enumerate() {
                    inverse[axis] = i;
                }
                self.apply(Op::Permute(inverse), g, input)
            }
            Op::Sum(axes, keep) => {
                if !keep {
                    let mut expanded = input.clone();
                    for axis in axes {
                        expanded.dims[axis] = 1;
                    }
                    g = self.apply(Op::Reshape, g, expanded)?;
                }
                self.apply(Op::Broadcast, g, input)
            }
            Op::Broadcast => {
                let mut reduced = self.direction_type(g)?;
                let leading = reduced.dims.len() - input.dims.len();
                let mut axes = Vec::new();
                for (i, n) in reduced.dims.iter_mut().enumerate() {
                    if i < leading || *n != input.dims[i - leading] {
                        axes.push(i);
                        *n = 1;
                    }
                }
                if !axes.is_empty() {
                    g = self.apply(Op::Sum(axes, true), g, reduced)?;
                }
                if leading > 0 {
                    g = self.apply(Op::Reshape, g, input)?;
                }
                Ok(g)
            }
            _ => Err(invalid("nonlinear action")),
        }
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
        let ctx = &self.function.ctx;
        let block = self.function.entry().deref(ctx);
        let mut b = Builder::new(
            self.residuals.iter().chain(&self.inputs).cloned().collect(),
            self.outputs.clone(),
        );
        let mut ids: HashMap<_, _> = block.arguments().enumerate().map(|(i, v)| (v, i)).collect();
        let mut ops: Vec<_> = block.iter(ctx).collect();
        let ret = ops.pop().ok_or_else(|| invalid("missing return"))?;
        for (i, ptr) in ops.into_iter().enumerate() {
            let op = ptr.deref(ctx);
            let result = op.get_result(0);
            let ty = spec(ctx, result.get_type(ctx))?;
            let mut args: Vec<_> = op.operands().map(|v| ids[&v]).collect();
            let operation = match rule(ctx, ptr)? {
                Rule::Zero => {
                    if ty.dims.is_empty() {
                        Op::Scalar(0)
                    } else {
                        let scalar = TensorType {
                            element: ty.element,
                            dims: vec![],
                        };
                        args.push(b.push(i, Op::Scalar(0), &[], scalar)?);
                        Op::Broadcast
                    }
                }
                Rule::Add => Op::Add,
                Rule::Scale => Op::Mul,
                Rule::Unary(action) => action,
                Rule::Matrix { left, transposed } => {
                    if transposed {
                        let mut t = spec(ctx, op.get_operand(0).get_type(ctx))?;
                        let n = t.dims.len();
                        let mut axes: Vec<_> = (0..n).collect();
                        axes.swap(n - 1, n - 2);
                        t.dims.swap(n - 1, n - 2);
                        args[0] = b.push(i, Op::Permute(axes), &args[..1], t)?;
                    }
                    if !left {
                        args.swap(0, 1);
                    }
                    Op::Matmul
                }
            };
            ids.insert(result, b.push(i, operation, &args, ty)?);
        }
        let outputs: Vec<_> = ret.deref(ctx).operands().map(|v| ids[&v]).collect();
        b.finish(&outputs)
    }
}

impl Function {
    /// Check an imported linear function against the residual prefix supplied
    /// by its primal signature. Rebuild through the same typed rules as AD.
    pub fn verify_linear(&self, residuals: &[TensorType]) -> Result<VerifiedLinearFunction> {
        use crate::dialect::ReturnOp;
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
