use super::{Action, Draft, VerifiedLinearProgram};
use crate::{Result, Shape};

impl<R: Clone> Action<R> {
    // Eager fragments consume the same shape rules without staging a function.
    pub(crate) fn adjoint(
        &self,
        input: &Shape,
        output: &Shape,
        mut emit: impl FnMut(Self) -> Result<()>,
    ) -> Result<()> {
        use crate::ir::portable::linear::{ShapeAction, shape_adjoint};
        let shape = match self {
            Self::Scale(_) | Self::Neg => return emit(self.clone()),
            Self::Cast(from, to) => return emit(Self::Cast(*to, *from)),
            Self::Index(action) => return emit(Self::Index(action.transpose())),
            Self::Reshape(_) => ShapeAction::Reshape,
            Self::Permute(axes) => ShapeAction::Permute(axes),
            Self::Sum(axes, keep) => ShapeAction::Reduce(axes, *keep),
            Self::Broadcast(_) => ShapeAction::Broadcast,
        };
        shape_adjoint(input.dims(), output.dims(), shape, |term, dims| {
            emit(match term {
                ShapeAction::Reshape => Self::Reshape(dims.into()),
                ShapeAction::Permute(axes) => Self::Permute(axes.to_vec()),
                ShapeAction::Reduce(axes, keep) => Self::Sum(axes.to_vec(), keep),
                ShapeAction::Broadcast => Self::Broadcast(dims.into()),
            })
        })
    }
}

/// Reverse an immutable proof and verify the resulting program again.
pub fn transpose(program: &VerifiedLinearProgram) -> Result<VerifiedLinearProgram> {
    let oriented = |map: &VerifiedLinearProgram| {
        if let Some(schema) = program.0.schema.get() {
            map.0
                .schema
                .get_or_init(|| schema.reorient(map, map.0.recovery.as_ref()));
        }
        map.clone()
    };
    if let Some(existing) = program.0.transpose.get() {
        return Ok(oriented(existing));
    }
    let plan = program
        .0
        .plan
        .thaw()
        .map_err(crate::ir::staging::compilation)?
        .transpose()
        .map_err(crate::ir::staging::compilation)?
        .freeze()
        .map_err(crate::ir::staging::compilation)?;
    let mut b = Draft::new(&program.output_specs());
    b.residuals = program.0.residuals.clone();
    b.bindings = program.0.bindings.clone();
    for (i, step) in plan.steps().iter().enumerate() {
        let mut spec = crate::ir::staging::frozen::spec(step.result.clone())?;
        if let Some(&j) = step.directions.first() {
            spec.device = b.specs[j].device.clone()
        } else if let Some(pos) = plan.returns().iter().position(|&id| id == b.inputs + i) {
            spec.device = program.inputs()[pos].device.clone();
        }
        if let crate::ir::portable::linear::Rule::Call {
            binding,
            transposed,
        } = step.rule
            && let super::dialect::Binding::DeviceCopy { from, to } = &b.bindings[binding]
        {
            spec.device = if transposed { from } else { to }.clone();
        }
        b.specs.push(spec);
    }
    let mut result = b.publish(plan)?;
    if let Some(r) = &program.0.recovery {
        result.recover(r.clone())?;
    }
    Ok(oriented(program.0.transpose.get_or_init(|| result)))
}
