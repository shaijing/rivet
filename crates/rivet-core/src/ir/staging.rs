//! Pliron staging, portable tensor attributes and executable snapshots.
pub(super) mod attributes;
mod operations;
mod regions;
pub use operations::*;
use rivet_ir::RegionKind;
mod differentiate;
pub(super) mod trace;
pub use differentiate::IrLinearization;
pub(super) mod frozen;
#[cfg(test)]
mod parity;

use super::{Primitive, Program, TensorSpec};
use crate::{DType, Error, Result};
pub use frozen::{FrozenProgram, StatefulProgram};
use rivet_ir::{Builder, Function, Op, TensorType};

pub(super) fn compilation(error: rivet_ir::IrError) -> Error {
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

pub(super) fn logical_type(spec: &TensorSpec) -> Result<TensorType> {
    let element = spec.dtype.into();
    Ok(TensorType {
        element,
        dims: spec.shape.dims().to_vec(),
    })
}

pub(super) fn encode(op: &Primitive) -> Result<Op> {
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
                DType::F16 => value
                    .to_vec::<half::f16>()?
                    .into_iter()
                    .map(|v| u64::from(v.to_bits()))
                    .collect(),
                DType::BF16 => value
                    .to_vec::<half::bf16>()?
                    .into_iter()
                    .map(|v| u64::from(v.to_bits()))
                    .collect(),
                _ => value
                    .to_dtype(DType::I64)?
                    .to_vec::<i64>()?
                    .into_iter()
                    .map(|v| v as u64)
                    .collect(),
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
        Primitive::Loop(l) => Op::Region(
            l.kind(),
            l.regions.iter().map(regions::body).collect::<Result<_>>()?,
        ),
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

impl Program {
    pub(in crate::ir) fn function(&self) -> Result<Function> {
        regions::body(self)?.thaw().map_err(compilation)
    }
    fn prepare_ir(&self, cse: bool) -> Result<Function> {
        let mut ir = self.function()?;
        if cse {
            ir.eliminate_duplicates()
                .map_err(crate::ir::staging::compilation)?;
        }
        Ok(ir)
    }

    /// Export the verified static CPU tensor program in Pliron diagnostic syntax.
    pub fn pliron_ir(&self, cse: bool) -> Result<String> {
        Ok(self.prepare_ir(cse)?.text())
    }

    /// Freeze verified SSA, copying runtime captures into portable attributes.
    pub fn freeze(&self, cse: bool) -> Result<FrozenProgram> {
        // Captures need portable copies. Opaque operations must go through
        // the export checks even when an in-process plan already exists.
        if !cse
            && self.inputs().iter().all(|s| s.device.is_cpu())
            && self
                .body
                .steps
                .iter()
                .all(|s| s.spec.device.is_cpu() && !trace::requires_binding(&s.op))
        {
            return self.execution.export(self);
        }
        FrozenProgram::lower(&self.prepare_ir(cse)?)
    }
}
