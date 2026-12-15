//! Portable regions carry closed definitions, including constants and keys.
use super::{Primitive, Program, TensorSpec, encode, frozen, tensor_type};
use crate::ir::portable::{ExecutionPlan, RegionKind};
use crate::{
    Error, Result,
    ir::{Branch, linear::CustomDerivative},
};

pub(super) fn body(p: &Program) -> Result<ExecutionPlan> {
    p.body.export(tensor_type, encode)
}

pub(super) fn restore(plan: ExecutionPlan) -> Result<Program> {
    let inputs = plan
        .inputs
        .iter()
        .cloned()
        .map(frozen::spec)
        .collect::<Result<_>>()?;
    Program::bind_function(
        &plan.thaw().map_err(super::compilation)?,
        Default::default(),
        inputs,
    )
}

pub(super) fn decode(
    kind: RegionKind,
    bodies: Vec<ExecutionPlan>,
    result: &TensorSpec,
) -> Result<Primitive> {
    let mut arms = bodies
        .into_iter()
        .map(restore)
        .collect::<Result<Vec<_>>>()?;
    if let RegionKind::While(m) | RegionKind::For(m) | RegionKind::Scan(m) = kind {
        return Ok(Primitive::Loop(crate::ir::loops::Loop::new(m, arms)));
    }
    if let RegionKind::Cond(rank) | RegionKind::Switch(rank) = kind {
        let mut branch = Branch::new(matches!(kind, RegionKind::Cond(_)), &arms)?;
        branch.rank = rank;
        return Ok(Primitive::Branch(branch));
    }
    let p = arms
        .pop()
        .ok_or_else(|| Error::Compilation("missing region".into()))?;
    if matches!(kind, RegionKind::Checkpoint) {
        Ok(Primitive::Remat(p.into()))
    } else {
        Ok(Primitive::Custom(CustomDerivative::restore(
            kind,
            result.clone(),
            p,
        )?))
    }
}
