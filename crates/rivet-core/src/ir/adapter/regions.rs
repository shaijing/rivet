//! Portable regions carry closed definitions, including constants and keys.
use super::{Primitive, Program, TensorSpec, encode, frozen, tensor_type};
use crate::{
    Error, Result,
    ir::{Branch, Instruction, linear::CustomDerivative},
};
use rivet_ir::{ExecutionPlan, RegionKind, Step};

pub(super) fn body(p: &Program) -> Result<ExecutionPlan> {
    let inputs = p
        .inputs()
        .iter()
        .map(tensor_type)
        .collect::<Result<Vec<_>>>()?;
    let outputs = p
        .output_specs()
        .iter()
        .map(tensor_type)
        .collect::<Result<_>>()?;
    let steps = p
        .instructions()
        .iter()
        .enumerate()
        .map(|(i, s)| {
            Ok(Step {
                source: i,
                op: encode(&s.op)?,
                args: s.args.clone(),
                result: tensor_type(&s.spec)?,
                destination: Some(inputs.len() + i),
                release: vec![],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ExecutionPlan {
        slot_count: inputs.len() + steps.len(),
        inputs,
        outputs,
        steps,
        returns: p.outputs().to_vec(),
    })
}

pub(super) fn restore(plan: ExecutionPlan) -> Result<Program> {
    let inputs = plan
        .inputs
        .into_iter()
        .map(frozen::spec)
        .collect::<Result<_>>()?;
    let steps = plan
        .steps
        .into_iter()
        .map(|s| {
            let spec = frozen::spec(s.result)?;
            Ok(Instruction {
                op: frozen::decode(s.op, &spec)?,
                args: s.args,
                spec,
            })
        })
        .collect::<Result<_>>()?;
    let p = Program::new(inputs, steps, plan.returns);
    p.validate()?;
    Ok(p)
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
