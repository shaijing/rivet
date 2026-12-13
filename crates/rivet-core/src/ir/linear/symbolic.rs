//! Specialize verified linear SSA by symbolic activity, never numerical values.
use super::{Draft, LinearMap, Program, VerifiedLinearProgram, check_slots, mode, remat};
use crate::{
    Result, Tensor,
    autograd::{AutogradErrorKind, Tangent},
};

#[derive(Debug, Clone)]
pub(super) struct Specialization {
    active: Vec<bool>,
    program: Program,
    present: Vec<bool>,
}
impl VerifiedLinearProgram {
    // At most one mask is retained per orientation. Do not retain runtime
    // values or hold the lock during lowering or execution.
    fn specialize(&self, active: Vec<bool>) -> Result<Specialization> {
        if let Some(cached) = self
            .0
            .sparse
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            && cached.active == active
        {
            return Ok(cached.clone());
        }
        let mut draft = Draft::new(self.inputs());
        draft.specs = self.0.specs.clone();
        draft.residuals = self.0.residuals.clone();
        draft.bindings = self.0.bindings.clone();
        let (mut program, present) = draft.lower_masked(&self.0.plan, Some(&active))?;
        if let Some(recovery) = &self.0.recovery {
            program = remat::compose(recovery, &program)?;
        }
        let result = Specialization {
            active,
            program,
            present,
        };
        *self.0.sparse.lock().unwrap_or_else(|e| e.into_inner()) = Some(result.clone());
        Ok(result)
    }
}
impl LinearMap {
    /// A concrete zero tensor participates in IEEE arithmetic. Only explicit
    /// symbolic markers suppress evaluation of the corresponding linear path.
    pub fn apply_symbolic(&self, directions: &[Tangent]) -> Result<Vec<Tangent>> {
        let specs = self.program.inputs();
        if specs.len() != directions.len() {
            return Err(crate::ir::invalid("expected one direction per input"));
        }
        if !mode::active().contains_id(self.parent) {
            return Err(crate::autograd::higher_order(
                "linear_apply",
                crate::DType::F64,
            ));
        }
        let mut values: Vec<Tensor> = vec![];
        let mut mask = Vec::with_capacity(specs.len());
        for (i, (spec, d)) in specs.iter().zip(directions).enumerate() {
            let value = d.validate("linear_apply", spec.dtype, i)?;
            if let Some(t) = value {
                check_slots(
                    std::slice::from_ref(spec),
                    std::slice::from_ref(t),
                    "linear_apply",
                    AutogradErrorKind::SeedMismatch,
                )?;
                values.push(t.clone())
            }
            let active = value.is_some();
            mask.push(active);
        }
        let outputs = self.program.output_specs();
        let (present, values) = if values.is_empty() {
            (vec![false; outputs.len()], vec![])
        } else {
            let map = self.program.specialize(mask)?;
            (map.present, self.execute(&map.program, &values)?)
        };
        let mut values = values.into_iter();
        Ok(outputs
            .iter()
            .zip(present)
            .map(|(spec, live)| {
                if live {
                    Tangent::Value(values.next().expect("verified live return"))
                } else if spec.dtype.is_int() {
                    Tangent::NoTangent
                } else {
                    Tangent::Zero
                }
            })
            .collect())
    }
}
