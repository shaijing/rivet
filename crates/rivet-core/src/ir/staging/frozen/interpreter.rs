//! Immutable execution records. Only lowering needs the primitive registry.
use super::{ConstantPool, FrozenProgram, ProgramSignature, invalid};
use crate::ir::loops;
use crate::ir::{IndexAction, RandomDraw};
use crate::{
    Result, Tensor,
    autograd::AutocastGuard,
    ir::{Primitive, TensorSpec},
};

#[derive(Debug)]
pub(super) enum Opcode {
    Call(FrozenProgram, Vec<usize>),
    Constant(usize),
    Scalar(f64, crate::DType),
    Checkpoint(FrozenProgram, usize),
    Loop(loops::Loop, Vec<usize>),
    Branch(Vec<FrozenProgram>, bool, Vec<usize>),
    Custom(crate::ir::linear::FrozenCustom, Vec<usize>),
    Sub(usize, usize),
    Div(usize, usize),
    Pow(usize, usize),
    Atan2(usize, usize),
    Hypot(usize, usize),
    Minimum(usize, usize),
    Maximum(usize, usize),
    Abs(usize),
    Select(usize, usize, usize),
    Neg(usize),
    Exp(usize),
    Log(usize),
    Tanh(usize),
    Sqrt(usize),
    Sigmoid(usize),
    Compare(usize, usize, crate::OpKind),
    LoopGuard(usize, usize),
    LoopIndex(usize),
    StopGradient(usize),
    Index(usize, IndexAction),
    IndexedAdd(usize, usize, IndexAction),
    Random(RandomDraw),
    Special(usize, crate::Special),
    Powf(usize, f64),
    Permute(usize, Vec<usize>),
    Cast(usize),
    Add(usize, usize),
    Mul(usize, usize),
    Matmul(usize, usize),
    Log1p(usize),
    Expm1(usize),
    Asin(usize),
    Acos(usize),
    Atan(usize),
    Sinh(usize),
    Cosh(usize),
    Asinh(usize),
    Acosh(usize),
    Atanh(usize),
    Deg2Rad(usize),
    Rad2Deg(usize),
    Softplus(usize),
    Floor(usize),
    Copy(usize),
    Contiguous(usize),
    ForceContiguous(usize),
    Factor(crate::ir::MatrixFunction, usize, Option<(usize, bool)>),
    DeviceCopy(usize, crate::Device),
    Sin(usize),
    Cos(usize),
    Reshape(usize),
    Broadcast(usize),
    Reduction {
        kind: crate::OpKind,
        input: usize,
        axes: Vec<isize>,
        keep: bool,
    },
}

impl Opcode {
    pub(super) fn lower(
        op: Primitive,
        args: &[usize],
        constants: &mut ConstantPool,
    ) -> Result<Self> {
        let kind = op.kind();
        Ok(match (op, args) {
            (Primitive::Remat(body), [x]) => Self::Checkpoint(body.execution.clone(), *x),
            (Primitive::Branch(branch), args) => Self::Branch(
                branch
                    .branches()
                    .iter()
                    .map(|p| p.execution.clone())
                    .collect(),
                branch.conditional,
                args.to_vec(),
            ),
            (Primitive::Loop(l), args) => Self::Loop(l, args.to_vec()),
            (Primitive::Custom(rule), args) => Self::Custom(rule.freeze()?, args.to_vec()),
            (Primitive::Scalar(value, dtype), []) => Self::Scalar(value, dtype),
            (Primitive::Constant(value), []) => {
                let index = constants.0.len();
                constants.0.push(value);
                Self::Constant(index)
            }
            (Primitive::Sub, &[a, b]) => Self::Sub(a, b),
            (Primitive::Div, &[a, b]) => Self::Div(a, b),
            (Primitive::Pow, &[a, b]) => Self::Pow(a, b),
            (Primitive::Atan2, &[a, b]) => Self::Atan2(a, b),
            (Primitive::Hypot, &[a, b]) => Self::Hypot(a, b),
            (Primitive::Minimum, &[a, b]) => Self::Minimum(a, b),
            (Primitive::Maximum, &[a, b]) => Self::Maximum(a, b),
            (Primitive::WhereCond, &[m, a, b]) => Self::Select(m, a, b),
            (Primitive::Abs, &[a]) => Self::Abs(a),
            (Primitive::LoopGuard, &[a, b]) => Self::LoopGuard(a, b),
            (
                p @ (Primitive::Less
                | Primitive::Eq
                | Primitive::Ne
                | Primitive::Le
                | Primitive::Ge),
                &[a, b],
            ) => Self::Compare(a, b, p.kind()),
            (Primitive::Neg, &[x]) => Self::Neg(x),
            (Primitive::Exp, &[x]) => Self::Exp(x),
            (Primitive::Log, &[x]) => Self::Log(x),
            (Primitive::Tanh, &[x]) => Self::Tanh(x),
            (Primitive::Sqrt, &[x]) => Self::Sqrt(x),
            (Primitive::Sigmoid, &[x]) => Self::Sigmoid(x),
            (Primitive::LoopIndex, &[x]) => Self::LoopIndex(x),
            (Primitive::StopGradient, &[x]) => Self::StopGradient(x),
            (Primitive::Cast(_), &[x]) => Self::Cast(x),
            (Primitive::Random(draw), []) => Self::Random(draw),
            (Primitive::Special(op), &[x]) => Self::Special(x, op),
            (Primitive::Powf(exponent), &[x]) => Self::Powf(x, exponent),
            (Primitive::Permute(order), &[x]) => Self::Permute(x, order),
            (Primitive::Index(action), &[x]) => Self::Index(x, action),
            (Primitive::IndexedAdd(action), &[base, src]) => Self::IndexedAdd(base, src, action),
            (Primitive::Add, &[a, b]) => Self::Add(a, b),
            (Primitive::Mul, &[a, b]) => Self::Mul(a, b),
            (Primitive::Matmul, &[a, b]) => Self::Matmul(a, b),
            (Primitive::Log1p, &[x]) => Self::Log1p(x),
            (Primitive::Expm1, &[x]) => Self::Expm1(x),
            (Primitive::Asin, &[x]) => Self::Asin(x),
            (Primitive::Acos, &[x]) => Self::Acos(x),
            (Primitive::Atan, &[x]) => Self::Atan(x),
            (Primitive::Sinh, &[x]) => Self::Sinh(x),
            (Primitive::Cosh, &[x]) => Self::Cosh(x),
            (Primitive::Asinh, &[x]) => Self::Asinh(x),
            (Primitive::Acosh, &[x]) => Self::Acosh(x),
            (Primitive::Atanh, &[x]) => Self::Atanh(x),
            (Primitive::Deg2Rad, &[x]) => Self::Deg2Rad(x),
            (Primitive::Rad2Deg, &[x]) => Self::Rad2Deg(x),
            (Primitive::Softplus, &[x]) => Self::Softplus(x),
            (Primitive::Floor, &[x]) => Self::Floor(x),
            (Primitive::Copy, &[x]) => Self::Copy(x),
            (Primitive::Contiguous, &[x]) => Self::Contiguous(x),
            (Primitive::ForceContiguous, &[x]) => Self::ForceContiguous(x),
            (Primitive::Factor(f), &[x]) => Self::Factor(f, x, None),
            (Primitive::FactorJvp(f), &[x, d]) => Self::Factor(f, x, Some((d, false))),
            (Primitive::FactorVjp(f), &[x, d]) => Self::Factor(f, x, Some((d, true))),
            (Primitive::DeviceCopy(d), &[x]) => Self::DeviceCopy(x, d),
            (Primitive::Sin, &[x]) => Self::Sin(x),
            (Primitive::Cos, &[x]) => Self::Cos(x),
            (Primitive::Reshape(_), &[x]) => Self::Reshape(x),
            (Primitive::Broadcast(_), &[x]) => Self::Broadcast(x),
            (
                Primitive::Sum(axes, keep)
                | Primitive::Mean(axes, keep)
                | Primitive::Min(axes, keep)
                | Primitive::Max(axes, keep),
                &[input],
            ) => Self::Reduction {
                kind,
                input,
                axes: axes
                    .into_iter()
                    .map(|axis| {
                        isize::try_from(axis).map_err(|_| invalid("reduction axis exceeds isize"))
                    })
                    .collect::<Result<_>>()?,
                keep,
            },
            _ => return Err(invalid("unsupported operation or operand count")),
        })
    }
}

#[derive(Debug)]
pub(super) struct Step {
    pub opcode: Opcode,
    pub info: crate::ir::OperationInfo,
    pub results: Vec<(TensorSpec, Option<usize>)>,
    pub release: Vec<usize>,
}

#[derive(Debug)]
pub(super) struct ExecutionPlan {
    pub steps: Vec<Step>,
    pub slot_count: usize,
    pub returns: Vec<usize>,
    pub output_ids: Vec<usize>,
    pub types: Vec<crate::ir::ValueType>,
}

impl ExecutionPlan {
    pub(super) fn run(
        &self,
        signature: &ProgramSignature,
        constants: &ConstantPool,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>> {
        if inputs.len() != signature.inputs.len() {
            return Err(crate::Error::InvalidArgument {
                op: "program",
                reason: "wrong number of inputs",
            });
        }
        let _precision = AutocastGuard::new(None);
        let mut slots = vec![None; self.slot_count];
        for ((slot, input), spec) in slots.iter_mut().zip(inputs).zip(&signature.inputs) {
            spec.check(input)?;
            *slot = Some(input.clone());
        }

        for step in &self.steps {
            let read = |slot: usize| slots[slot].as_ref().expect("verified live operand");
            let many = match &step.opcode {
                Opcode::Call(body, args) => {
                    Some(body.run(&args.iter().map(|&i| read(i).clone()).collect::<Vec<_>>())?)
                }
                Opcode::Loop(op, args) if step.results.len() == 2 => {
                    let mut ys = None;
                    let carry = op.paired(
                        &args.iter().map(|&i| read(i).clone()).collect::<Vec<_>>(),
                        &mut ys,
                    )?;
                    Some(vec![
                        carry,
                        ys.ok_or_else(|| invalid("missing scan output"))?,
                    ])
                }
                _ => None,
            };
            if let Some(results) = many {
                if results.len() != step.results.len() {
                    return Err(invalid("operation result count mismatch"));
                }
                for &slot in &step.release {
                    slots[slot] = None;
                }
                for ((spec, dst), value) in step.results.iter().zip(results) {
                    spec.check(&value)?;
                    if let Some(slot) = dst {
                        slots[*slot] = Some(value)
                    }
                }
                continue;
            }
            let [(ty, destination)] = step.results.as_slice() else {
                return Err(invalid("expected single result"));
            };
            let result = match &step.opcode {
                Opcode::Call(..) => unreachable!("handled variadic call"),
                Opcode::Scalar(value, dtype) => Primitive::Scalar(*value, *dtype).execute(&[])?,
                Opcode::Checkpoint(body, x) => {
                    let body = body.clone();
                    crate::autograd::checkpoint(
                        move |t| Ok(body.run(std::slice::from_ref(t))?.remove(0)),
                        read(*x),
                    )?
                }
                Opcode::Branch(arms, conditional, args) => {
                    let inputs = args[1..]
                        .iter()
                        .map(|&i| read(i).clone())
                        .collect::<Vec<_>>();
                    crate::ir::branch::select(read(args[0]), arms.len(), *conditional, ty, |i| {
                        Ok(arms[i].run(&inputs)?.remove(0))
                    })?
                }
                Opcode::Loop(op, args) => {
                    op.execute(&args.iter().map(|&i| read(i)).collect::<Vec<_>>())?
                }
                Opcode::Custom(op, args) => {
                    op.execute(&args.iter().map(|&slot| read(slot)).collect::<Vec<_>>())?
                }
                Opcode::Constant(index) => constants.0[*index].clone(),
                Opcode::Sub(a, b) => read(*a).broadcast_sub(read(*b))?,
                Opcode::Div(a, b) => read(*a).broadcast_div(read(*b))?,
                Opcode::Pow(a, b) => read(*a).broadcast_pow(read(*b))?,
                Opcode::Atan2(a, b) => read(*a).atan2(read(*b))?,
                Opcode::Hypot(a, b) => read(*a).hypot(read(*b))?,
                Opcode::Minimum(a, b) => read(*a).broadcast_minimum(read(*b))?,
                Opcode::Maximum(a, b) => read(*a).broadcast_maximum(read(*b))?,
                Opcode::Select(m, a, b) => Primitive::select(read(*m), read(*a), read(*b))?,
                Opcode::Abs(x) => read(*x).abs()?,
                Opcode::Neg(x) => read(*x).neg()?,
                Opcode::Exp(x) => read(*x).exp()?,
                Opcode::Log(x) => read(*x).log()?,
                Opcode::Tanh(x) => read(*x).tanh()?,
                Opcode::Sqrt(x) => read(*x).sqrt()?,
                Opcode::Sigmoid(x) => read(*x).sigmoid()?,
                Opcode::Compare(a, b, kind) => {
                    Primitive::predicate(*kind, read(*a), read(*b), &ty.shape)?
                }
                Opcode::Random(draw) => draw.materialize()?,
                Opcode::Index(x, action) => action.execute(read(*x))?,
                Opcode::IndexedAdd(base, src, action) => {
                    action.execute_add(read(*base), read(*src))?
                }
                Opcode::LoopGuard(pred, x) => loops::guard(read(*pred), read(*x))?,
                Opcode::LoopIndex(x) => loops::check_index(read(*x))?,
                Opcode::Special(x, op) => read(*x).special(*op)?,
                Opcode::Powf(x, exponent) => read(*x).powf(*exponent)?,
                Opcode::Permute(x, order) => read(*x).permute(order)?,
                Opcode::Cast(x) => read(*x).to_dtype(ty.dtype)?,
                Opcode::StopGradient(x) => read(*x).detach(),
                Opcode::Add(a, b) => read(*a).broadcast_add(read(*b))?,
                Opcode::Mul(a, b) => read(*a).broadcast_mul(read(*b))?,
                Opcode::Matmul(a, b) => read(*a).broadcast_matmul(read(*b))?,
                Opcode::Log1p(x) => read(*x).log1p()?,
                Opcode::Expm1(x) => read(*x).expm1()?,
                Opcode::Asin(x) => read(*x).asin()?,
                Opcode::Acos(x) => read(*x).acos()?,
                Opcode::Atan(x) => read(*x).atan()?,
                Opcode::Sinh(x) => read(*x).sinh()?,
                Opcode::Cosh(x) => read(*x).cosh()?,
                Opcode::Asinh(x) => read(*x).asinh()?,
                Opcode::Acosh(x) => read(*x).acosh()?,
                Opcode::Atanh(x) => read(*x).atanh()?,
                Opcode::Deg2Rad(x) => read(*x).deg2rad()?,
                Opcode::Rad2Deg(x) => read(*x).rad2deg()?,
                Opcode::Softplus(x) => read(*x).softplus()?,
                Opcode::Floor(x) => read(*x).floor()?,
                Opcode::Copy(x) => read(*x).copy()?,
                Opcode::Contiguous(x) => read(*x).contiguous()?,
                Opcode::ForceContiguous(x) => read(*x).force_contiguous()?,
                Opcode::Factor(f, x, None) => f.evaluate(read(*x))?,
                Opcode::Factor(f, x, Some((d, rev))) => f.derivative(read(*x), read(*d), *rev)?,
                Opcode::DeviceCopy(x, d) => read(*x).copy_to(d)?,
                Opcode::Sin(x) => read(*x).sin()?,
                Opcode::Cos(x) => read(*x).cos()?,
                Opcode::Reshape(x) => read(*x).reshape(&ty.shape)?,
                Opcode::Broadcast(x) => read(*x).broadcast_as(&ty.shape)?,
                Opcode::Reduction {
                    input,
                    axes,
                    keep,
                    kind,
                } => match *axes.as_slice() {
                    _ if *kind == crate::OpKind::Min => read(*input).min_dims(axes, *keep)?,
                    _ if *kind == crate::OpKind::Max => read(*input).max_dims(axes, *keep)?,
                    [axis] if *kind == crate::OpKind::Mean && *keep => {
                        read(*input).mean_keepdim(axis as usize)?
                    }
                    [axis] if *kind == crate::OpKind::Mean => read(*input).mean(axis as usize)?,
                    _ if *kind == crate::OpKind::Mean => read(*input).mean_dims(axes, *keep)?,
                    [axis] if *keep => read(*input).sum_keepdim(axis as usize)?,
                    [axis] => read(*input).sum(axis as usize)?,
                    _ => read(*input).sum_dims(axes, *keep)?,
                },
            };
            ty.check(&result)?;
            for &slot in &step.release {
                slots[slot] = None;
            }
            if let Some(&slot) = destination.as_ref() {
                slots[slot] = Some(result);
            }
        }
        Ok(self
            .returns
            .iter()
            .map(|&slot| slots[slot].as_ref().expect("verified return").clone())
            .collect())
    }
}
