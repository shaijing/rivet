//! Rematerialization is explicit until the final executable boundary.
//! Store only the input slot of a pure region in the linear environment.
use super::{Expr, Primitive, Program, TensorSpec, Trace, invalid};
use crate::Result;
use std::sync::Arc;

impl Expr {
    /// Attach a unary, single-output recomputation region.
    pub fn checkpoint(&self, body: &Program) -> Result<Self> {
        self.bind(Primitive::Remat(Arc::new(body.clone())), &[self])
    }
}
impl Program {
    pub(super) fn remat_output(&self, x: &TensorSpec) -> Result<TensorSpec> {
        if self.inputs() != std::slice::from_ref(x) || self.body.outputs.len() != 1 {
            return Err(invalid(
                "checkpoint requires a unary, single-output region with matching input",
            ));
        }

        Ok(self.spec(self.body.outputs[0]).clone())
    }
    /// Copy a region into an enclosing SSA arena using explicitly supplied
    /// value IDs. Only validated private programs reach this routine.
    pub(super) fn append_region(&self, trace: &mut Trace, slots: Vec<usize>) -> Result<Vec<usize>> {
        self.append_to(trace, slots, true)
    }
    pub(super) fn append_to(
        &self,
        trace: &mut Trace,
        mut slots: Vec<usize>,
        inline: bool,
    ) -> Result<Vec<usize>> {
        debug_assert_eq!(slots.len(), self.body.inputs.len());
        for group in self.groups() {
            let step = &group[0];
            let args = step.args.iter().map(|&i| slots[i]).collect::<Vec<_>>();
            if group.len() > 1 {
                slots.extend(trace.push_group(group, &args)?);
                continue;
            }
            let id = if inline && let Primitive::Remat(p) = &step.op {
                p.append_region(trace, args)?[0]
            } else {
                trace.push(step.op.clone(), &args, &step.spec)?
            };
            slots.push(id);
        }
        Ok(self.body.outputs.iter().map(|&i| slots[i]).collect())
    }

    pub(super) fn inline_remat(&self) -> Result<Self> {
        if !self
            .body
            .steps
            .iter()
            .any(|s| matches!(s.op, Primitive::Remat(_)))
        {
            return Ok(self.clone());
        }
        let mut trace = Trace::new(self.inputs())?;
        let outputs = self.append_region(&mut trace, (0..self.inputs().len()).collect())?;
        trace.finish(self.inputs().to_vec(), &outputs)
    }
}
