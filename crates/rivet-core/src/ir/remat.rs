//! Rematerialization is explicit until the final executable boundary.
//! Store only the input slot of a pure region in the linear environment.
use super::{Expr, Instruction, Primitive, Program, TensorSpec, invalid};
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
        self.validate()?;
        Ok(self.spec(self.body.outputs[0]).clone())
    }
    /// Copy a region into an enclosing SSA arena using explicitly supplied
    /// value IDs. Only validated private programs reach this routine.
    pub(super) fn append_region(
        &self,
        base: usize,
        steps: &mut Vec<Instruction>,
        mut slots: Vec<usize>,
    ) -> Vec<usize> {
        debug_assert_eq!(slots.len(), self.body.inputs.len());
        for step in &self.body.steps {
            let args = step.args.iter().map(|&i| slots[i]).collect::<Vec<_>>();
            let id = if let Primitive::Remat(p) = &step.op {
                p.append_region(base, steps, args)[0]
            } else {
                let id = base + steps.len();
                steps.push(Instruction {
                    op: step.op.clone(),
                    spec: step.spec.clone(),
                    args,
                });
                id
            };
            slots.push(id);
        }
        self.body.outputs.iter().map(|&i| slots[i]).collect()
    }

    pub(super) fn inline_remat(&self) -> Result<Self> {
        self.validate()?;
        if !self
            .body
            .steps
            .iter()
            .any(|s| matches!(s.op, Primitive::Remat(_)))
        {
            return Ok(self.clone());
        }
        let mut steps = Vec::new();
        let outputs = self.append_region(
            self.body.inputs.len(),
            &mut steps,
            (0..self.body.inputs.len()).collect(),
        );
        let p = Self::new(self.body.inputs.clone(), steps, outputs);
        p.validate()?;
        Ok(p)
    }
}
