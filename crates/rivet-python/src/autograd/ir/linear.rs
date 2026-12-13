//! Opaque checked maps, with one shared consumption state per Python object.
use super::residual::PySchema;
use super::{PyProgram, PyTensor, PyTensorSpec, Tree, failure};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::PyTypeError,
    prelude::*,
    types::PyTuple,
};
use rivet_core::{
    DType, Tensor,
    autograd::{AutogradError, AutogradErrorKind, LinearMap},
};
use std::sync::Mutex;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLinearBatchStats>()?;
    m.add_class::<PyLinearizedProgram>()?;
    m.add_class::<PyLinearMap>()
}

#[pyclass(name = "LinearBatchStats", module = "rivet.autograd", frozen, get_all)]
struct PyLinearBatchStats {
    lanes: usize,
    chunks: usize,
    programs: usize,
    instructions: usize,
}

#[pyclass(name = "LinearMap", module = "rivet.autograd", frozen)]
pub(in crate::autograd) struct PyLinearMap {
    handle: Mutex<Option<LinearMap>>,
    inputs: Tree,
    outputs: Tree,
    positional: bool,
}
impl PyLinearMap {
    pub(in crate::autograd) fn new(map: LinearMap, inputs: Tree, outputs: Tree) -> Self {
        Self {
            handle: Mutex::new(Some(map)),
            inputs,
            outputs,
            positional: true,
        }
    }
    fn get(&self, consume: bool) -> PyResult<LinearMap> {
        let value = {
            let mut slot = self.handle.lock().unwrap_or_else(|e| e.into_inner());
            if consume { slot.take() } else { slot.clone() }
        };
        value.ok_or_else(|| {
            crate::autograd::to_py_err(AutogradError {
                kind: AutogradErrorKind::Consumed,
                op: "linear_apply",
                dtype: DType::F64,
                reason: "linear mapping has already been consumed".into(),
            })
        })
    }
    fn run(&self, py: Python<'_>, args: &Bound<'_, PyTuple>, once: bool) -> PyResult<Py<PyAny>> {
        let map = self.get(once)?;
        let leaves = self.leaves(args)?;
        let values = py
            .detach(|| map.apply(&leaves))
            .map_err(|e| self.inputs.seed_error(e, map.program().inputs(), &leaves))?;
        self.outputs.derivatives(py, values)
    }
    fn leaves(&self, args: &Bound<'_, PyTuple>) -> PyResult<Vec<Tensor>> {
        let mut leaves = Vec::new();
        if self.positional {
            self.inputs.seeds(args.as_any(), &mut leaves)?;
        } else {
            if args.len() != 1 {
                return Err(PyTypeError::new_err("expected one output cotangent tree"));
            }
            self.inputs.seeds(&args.get_item(0)?, &mut leaves)?;
        }
        Ok(leaves)
    }
}

#[pymethods]
impl PyLinearMap {
    #[pyo3(signature=(*directions))]
    fn apply_symbolic(
        &self,
        py: Python<'_>,
        directions: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        use super::super::transforms::{symbolic_leaf, symbolic_tree};
        let map = self.get(false)?;
        let mut leaves = vec![];
        if self.positional {
            self.inputs
                .seeds_with(directions.as_any(), &mut leaves, symbolic_leaf)?;
        } else {
            if directions.len() != 1 {
                return Err(PyTypeError::new_err("expected one output cotangent tree"));
            }
            self.inputs
                .seeds_with(&directions.get_item(0)?, &mut leaves, symbolic_leaf)?;
        }
        let values = py.detach(|| map.apply_symbolic(&leaves)).map_err(failure)?;
        symbolic_tree(py, &self.outputs, values)
    }
    #[pyo3(signature=(*args,chunk_size=16))]
    fn batched_with_stats(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        chunk_size: usize,
    ) -> PyResult<(Py<PyAny>, PyLinearBatchStats)> {
        let map = self.get(false)?;
        let leaves = self.leaves(args)?;
        let (values, stats) = py
            .detach(|| map.apply_batched_with_stats(&leaves, chunk_size))
            .map_err(|e| match e {
                rivet_core::Error::InvalidArgument { .. } => failure(e),
                _ => self.inputs.seed_error(e, map.program().inputs(), &leaves),
            })?;
        Ok((
            self.outputs.derivatives(py, values)?,
            PyLinearBatchStats {
                lanes: stats.lanes,
                chunks: stats.chunks,
                programs: stats.programs,
                instructions: stats.instructions,
            },
        ))
    }
    #[pyo3(signature=(*args,chunk_size=16))]
    fn batched(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        chunk_size: usize,
    ) -> PyResult<Py<PyAny>> {
        Ok(self.batched_with_stats(py, args, chunk_size)?.0)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.inputs.traverse(&visit)?;
        self.outputs.traverse(&visit)
    }
    #[getter]
    fn residual_schema(&self) -> PyResult<Option<PySchema>> {
        Ok(self.get(false)?.residual_schema().cloned().map(PySchema))
    }
    #[getter]
    fn residual_bytes(&self) -> PyResult<usize> {
        Ok(self.get(false)?.residual_bytes())
    }
    #[getter]
    fn residual_uses(&self) -> PyResult<Vec<Vec<usize>>> {
        Ok(self.get(false)?.program().residual_uses())
    }
    #[getter]
    fn instructions(&self) -> PyResult<Vec<&'static str>> {
        Ok(self.get(false)?.program().instructions())
    }
    #[getter]
    fn residual_specs(&self) -> PyResult<Vec<PyTensorSpec>> {
        Ok(self
            .get(false)?
            .program()
            .residual_specs()
            .iter()
            .cloned()
            .map(|inner| PyTensorSpec { inner })
            .collect())
    }
    #[getter]
    fn residuals(&self) -> PyResult<Vec<PyTensor>> {
        Ok(self
            .get(false)?
            .residuals()
            .iter()
            .cloned()
            .map(PyTensor::from)
            .collect())
    }
    fn bind(&self, py: Python<'_>, residuals: Vec<Py<PyTensor>>) -> PyResult<Self> {
        let values = residuals
            .iter()
            .map(|t| t.get().inner.clone())
            .collect::<Vec<Tensor>>();
        let map = self.get(false)?.program().bind(&values).map_err(failure)?;
        Ok(Self {
            positional: self.positional,
            ..Self::new(
                map,
                self.inputs.copy(py, false),
                self.outputs.copy(py, false),
            )
        })
    }
    #[pyo3(signature=(*args))]
    fn apply(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.run(py, args, false)
    }
    #[pyo3(signature=(*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.run(py, args, false)
    }
    #[pyo3(signature=(*args))]
    fn apply_once(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.run(py, args, true)
    }
    fn transpose(&self, py: Python<'_>) -> PyResult<Self> {
        let map = self.get(false)?.transpose().map_err(failure)?;
        Ok(Self {
            positional: !self.positional,
            ..Self::new(
                map,
                self.outputs.copy(py, false),
                self.inputs.copy(py, false),
            )
        })
    }
}

#[pymethods]
impl PyProgram {
    /// Export verified Pliron text for static CPU F32 and F64 tensor programs.
    #[pyo3(signature = (*, cse=false))]
    fn pliron_ir(&self, py: Python<'_>, cse: bool) -> PyResult<String> {
        py.detach(|| self.inner.pliron_ir(cse)).map_err(failure)
    }

    fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(failure)
    }
    fn verify_linear(&self, py: Python<'_>) -> PyResult<PyLinearMap> {
        let map = py.detach(|| self.inner.verify_linear()).map_err(failure)?;
        Ok(PyLinearMap::new(
            map,
            self.input.copy(py, false),
            self.output.copy(py, false),
        ))
    }
}

#[pyclass(name = "LinearizedProgram", module = "rivet.autograd", frozen)]
pub(super) struct PyLinearizedProgram {
    pair: rivet_core::autograd::LinearizedProgram,
    input: Tree,
    output: Tree,
}
#[pymethods]
impl PyLinearizedProgram {
    #[getter]
    fn residual_schema(&self) -> PySchema {
        PySchema(self.pair.residual_schema().clone())
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }
    #[getter]
    fn residual_specs(&self) -> Vec<PyTensorSpec> {
        self.pair
            .linear()
            .residual_specs()
            .iter()
            .cloned()
            .map(|inner| PyTensorSpec { inner })
            .collect()
    }
    #[getter]
    fn instructions(&self) -> Vec<&'static str> {
        self.pair.linear().instructions()
    }
    #[getter]
    fn residual_uses(&self) -> Vec<Vec<usize>> {
        self.pair.linear().residual_uses()
    }
    #[getter]
    fn primal(&self, py: Python<'_>) -> PyProgram {
        let residuals = self
            .pair
            .linear()
            .residual_specs()
            .iter()
            .map(|_| Tree::Tensor)
            .collect();
        PyProgram {
            inner: self.pair.primal().clone(),
            input: self.input.copy(py, true),
            output: Tree::Tuple(vec![self.output.copy(py, true), Tree::Tuple(residuals)]),
        }
    }
    #[pyo3(signature=(*args))]
    fn __call__(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<(Py<PyAny>, PyLinearMap)> {
        let mut values = vec![];
        self.input.arguments(args.as_any(), &mut values, |x| {
            Ok(x.cast::<PyTensor>()?.get().inner.clone())
        })?;
        let (y, map) = py.detach(|| self.pair.run(&values)).map_err(failure)?;
        Ok((
            self.output.rebuild(py, &mut y.into_iter())?,
            PyLinearMap::new(map, self.input.copy(py, false), self.output.copy(py, false)),
        ))
    }
}

#[pymethods]
impl PyProgram {
    #[pyo3(signature=(*,policy=None))]
    pub(super) fn linearize(
        &self,
        py: Python<'_>,
        policy: Option<&super::residual::PyPolicy>,
    ) -> PyResult<PyLinearizedProgram> {
        let policy = super::residual::policy(policy);
        let pair = py
            .detach(|| self.inner.linearize_with_policy(policy))
            .map_err(failure)?;
        Ok(PyLinearizedProgram {
            pair,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
}
