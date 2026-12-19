//! Read-only access to the verified child programs and their operand mappings.

use crate::tensor::ir::*;

#[pyclass(module = "rivet", frozen)]
pub(super) struct RegionSignature(rivet_core::RegionSignature);

#[pymethods]
impl RegionSignature {
    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0.inputs.iter().map(|s| spec_dict(py, s)).collect()
    }
    #[getter]
    fn outputs<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0.outputs.iter().map(|s| spec_dict(py, s)).collect()
    }
}

#[pyclass(module = "rivet", frozen)]
pub(super) struct RegionCapture(rivet_core::RegionCapture);

#[pymethods]
impl RegionCapture {
    #[getter]
    fn parent_slot(&self) -> usize {
        self.0.parent_slot
    }
    #[getter]
    fn input(&self) -> usize {
        self.0.input
    }
}

#[pyclass(module = "rivet", frozen)]
pub(super) struct NestedRegion(pub(super) rivet_core::NestedRegion);

#[pymethods]
impl NestedRegion {
    #[getter]
    fn instruction(&self) -> usize {
        self.0.instruction
    }
    #[getter]
    fn primitive(&self) -> &'static str {
        match self.0.primitive {
            rivet_core::RegionPrimitive::Cond => "cond",
            rivet_core::RegionPrimitive::While { .. } => "while_loop",
            rivet_core::RegionPrimitive::Scan { .. } => "scan",
        }
    }
    #[getter]
    fn role(&self) -> &'static str {
        match self.0.role {
            rivet_core::RegionRole::TrueBranch => "true_branch",
            rivet_core::RegionRole::FalseBranch => "false_branch",
            rivet_core::RegionRole::Condition => "condition",
            rivet_core::RegionRole::Body => "body",
        }
    }
    #[getter]
    fn length(&self) -> Option<usize> {
        match self.0.primitive {
            rivet_core::RegionPrimitive::Scan { length } => Some(length),
            _ => None,
        }
    }
    #[getter]
    fn max_steps(&self) -> Option<usize> {
        match self.0.primitive {
            rivet_core::RegionPrimitive::While { max_steps } => max_steps,
            _ => None,
        }
    }
    #[getter]
    fn checkpoint(&self) -> bool {
        self.0.checkpoint
    }
    #[getter]
    fn signature(&self) -> RegionSignature {
        RegionSignature(self.0.signature.clone())
    }
    #[getter]
    fn captures(&self) -> Vec<RegionCapture> {
        self.0.captures.iter().copied().map(RegionCapture).collect()
    }
    #[getter]
    fn program(&self) -> FrozenProgram {
        FrozenProgram {
            inner: self.0.program.as_ref().clone(),
            output: Structure::Tuple,
        }
    }
}
