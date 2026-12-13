//! Bridge between Rivet's existing trace and the standalone tensor dialect.
mod attributes;
mod regions;
use rivet_ir::RegionKind;
mod differentiate;
pub(super) mod trace;
pub use differentiate::IrLinearization;
mod frozen;
#[cfg(test)]
mod parity;

use super::{Primitive, Program, TensorSpec};
use crate::{DType, Error, Result};
pub use frozen::{FrozenProgram, StatefulProgram};
use rivet_ir::{Builder, Element, Function, Op, TensorType};

fn compilation(error: rivet_ir::IrError) -> Error {
    Error::Compilation(error.to_string())
}

fn tensor_type(spec: &TensorSpec) -> Result<TensorType> {
    if !spec.device.is_cpu() {
        return Err(Error::Compilation(
            "Pliron requires CPU tensor inputs".into(),
        ));
    }
    logical_type(spec)
}

fn logical_type(spec: &TensorSpec) -> Result<TensorType> {
    let element = match spec.dtype {
        DType::F32 => Element::F32,
        DType::F64 => Element::F64,
        dtype => {
            return Err(Error::UnsupportedDTypeForOp {
                op: "pliron_ir",
                dtype,
            });
        }
    };
    Ok(TensorType {
        element,
        dims: spec.shape.dims().to_vec(),
    })
}

fn encode(op: &Primitive) -> Result<Op> {
    Ok(match op {
        Primitive::Add => Op::Add,
        Primitive::Mul => Op::Mul,
        Primitive::Sin => Op::Sin,
        Primitive::Cos => Op::Cos,
        Primitive::Sub => Op::Sub,
        Primitive::Div => Op::Div,
        Primitive::Pow => Op::Pow,
        Primitive::Atan2 => Op::Atan2,
        Primitive::Hypot => Op::Hypot,
        Primitive::Neg => Op::Neg,
        Primitive::Exp => Op::Exp,
        Primitive::Log => Op::Log,
        Primitive::Tanh => Op::Tanh,
        Primitive::Sqrt => Op::Sqrt,
        Primitive::Sigmoid => Op::Sigmoid,
        Primitive::Less => Op::Less,
        Primitive::LoopGuard => Op::LoopGuard,
        Primitive::LoopIndex => Op::LoopIndex,
        Primitive::StopGradient => Op::StopGradient,
        Primitive::Matmul => Op::Matmul,
        Primitive::Constant(value) => {
            let bits = match value.dtype() {
                DType::F32 => value
                    .to_vec::<f32>()?
                    .into_iter()
                    .map(|x| u64::from(x.to_bits()))
                    .collect(),
                DType::F64 => value
                    .to_vec::<f64>()?
                    .into_iter()
                    .map(f64::to_bits)
                    .collect(),
                dtype => {
                    return Err(Error::UnsupportedDTypeForOp {
                        op: "pliron_ir",
                        dtype,
                    });
                }
            };
            Op::Constant(bits)
        }
        Primitive::Scalar(value, _) => Op::Scalar(value.to_bits()),
        Primitive::Powf(value) => Op::Powf(value.to_bits()),
        Primitive::Permute(order) => Op::Permute(order.clone()),
        Primitive::Sum(dims, keep) => Op::Sum(dims.clone(), *keep),
        Primitive::Mean(dims, keep) => Op::Mean(dims.clone(), *keep),
        Primitive::Random(draw) => Op::Random {
            distribution: draw.name().into(),
            key: draw.key().state(),
            batch_rank: draw.batch_rank(),
        },
        Primitive::Special(kind) => attributes::encode_special(*kind),
        Primitive::Index(map) => Op::Index(attributes::encode_index(map)?),
        Primitive::IndexedAdd(map) => Op::IndexedAdd(attributes::encode_index(map)?),
        Primitive::Cast(_) => Op::Cast,
        Primitive::Reshape(_) => Op::Reshape,
        Primitive::Broadcast(_) => Op::Broadcast,
        Primitive::Remat(p) => Op::Region(RegionKind::Checkpoint, vec![regions::body(p)?]),
        Primitive::Branch(b) => Op::Region(
            if b.conditional {
                RegionKind::Cond(b.rank)
            } else {
                RegionKind::Switch(b.rank)
            },
            b.branches()
                .iter()
                .map(regions::body)
                .collect::<Result<_>>()?,
        ),
        Primitive::Custom(c) => {
            let (kind, p) = c.region();
            Op::Region(kind, vec![regions::body(p)?])
        }
    })
}

pub(super) fn import(program: &Program) -> Result<Function> {
    program.validate()?;
    let inputs = program
        .inputs()
        .iter()
        .map(tensor_type)
        .collect::<Result<_>>()?;
    let outputs = program
        .output_specs()
        .iter()
        .map(tensor_type)
        .collect::<Result<_>>()?;
    let mut builder = Builder::new(inputs, outputs);
    for (index, step) in program.instructions().iter().enumerate() {
        builder
            .push(
                index,
                encode(&step.op)?,
                &step.args,
                tensor_type(&step.spec)?,
            )
            .map_err(compilation)?;
    }
    builder.finish(program.outputs()).map_err(compilation)
}

impl Program {
    fn prepare_ir(&self, cse: bool) -> Result<(Function, FrozenProgram)> {
        let mut ir = import(self)?;
        let mut frozen = FrozenProgram::lower(&ir)?;
        if cse {
            ir.eliminate_duplicates().map_err(compilation)?;
            frozen = FrozenProgram::lower(&ir)?;
        }
        Ok((ir, frozen))
    }

    /// Export the verified static CPU F32/F64 program in Pliron diagnostic syntax.
    pub fn pliron_ir(&self, cse: bool) -> Result<String> {
        Ok(self.prepare_ir(cse)?.0.text())
    }

    /// Import into Pliron and freeze the verified SSA for reference execution.
    pub fn freeze(&self, cse: bool) -> Result<FrozenProgram> {
        // Captures need portable copies. Opaque operations must go through
        // the export checks even when an in-process plan already exists.
        if !cse
            && self.inputs().iter().all(|s| s.device.is_cpu())
            && self
                .instructions()
                .iter()
                .all(|s| s.spec.device.is_cpu() && !trace::requires_binding(&s.op))
        {
            return self.execution()?.export(self);
        }
        Ok(self.prepare_ir(cse)?.1)
    }
}
