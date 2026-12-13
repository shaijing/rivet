//! Immutable execution records. Only lowering needs the primitive registry.
use super::{ConstantPool, ProgramSignature, invalid};
use crate::{
    Result, Tensor,
    autograd::{AutocastGuard, Primitive, TensorSpec},
};

#[derive(Debug)]
pub(super) enum Opcode {
    Constant(usize),
    Add(usize, usize),
    Mul(usize, usize),
    Matmul(usize, usize),
    Sin(usize),
    Cos(usize),
    Reshape(usize),
    Broadcast(usize),
    Sum {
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
        Ok(match (op, args) {
            (op @ (Primitive::Constant(_) | Primitive::Scalar(..)), []) => {
                let index = constants.0.len();
                constants.0.push(op.execute(&[])?);
                Self::Constant(index)
            }
            (Primitive::Add, &[a, b]) => Self::Add(a, b),
            (Primitive::Mul, &[a, b]) => Self::Mul(a, b),
            (Primitive::Matmul, &[a, b]) => Self::Matmul(a, b),
            (Primitive::Sin, &[x]) => Self::Sin(x),
            (Primitive::Cos, &[x]) => Self::Cos(x),
            (Primitive::Reshape(_), &[x]) => Self::Reshape(x),
            (Primitive::Broadcast(_), &[x]) => Self::Broadcast(x),
            (Primitive::Sum(axes, keep), &[input]) => Self::Sum {
                input,
                axes: axes
                    .into_iter()
                    .map(|axis| {
                        isize::try_from(axis).map_err(|_| invalid("sum axis exceeds isize"))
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
    pub source: usize,
    pub result: TensorSpec,
    pub destination: Option<usize>,
    pub release: Vec<usize>,
}

#[derive(Debug)]
pub(super) struct ExecutionPlan {
    pub steps: Vec<Step>,
    pub slot_count: usize,
    pub returns: Vec<usize>,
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
            let result = match &step.opcode {
                Opcode::Constant(index) => constants.0[*index].clone(),
                Opcode::Add(a, b) => read(*a).broadcast_add(read(*b))?,
                Opcode::Mul(a, b) => read(*a).broadcast_mul(read(*b))?,
                Opcode::Matmul(a, b) => read(*a).broadcast_matmul(read(*b))?,
                Opcode::Sin(x) => read(*x).sin()?,
                Opcode::Cos(x) => read(*x).cos()?,
                Opcode::Reshape(x) => read(*x).reshape(&step.result.shape)?,
                Opcode::Broadcast(x) => read(*x).broadcast_as(&step.result.shape)?,
                Opcode::Sum { input, axes, keep } => match *axes.as_slice() {
                    [axis] if *keep => read(*input).sum_keepdim(axis as usize)?,
                    [axis] => read(*input).sum(axis as usize)?,
                    _ => read(*input).sum_dims(axes, *keep)?,
                },
            };
            step.result.check(&result)?;
            for &slot in &step.release {
                slots[slot] = None;
            }
            if let Some(slot) = step.destination {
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
