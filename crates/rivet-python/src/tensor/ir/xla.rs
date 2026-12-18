use super::{FrozenProgram, Program, Structure, args, input_error, spec_dict};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use rivet_xla as xla;

fn error(err: xla::Error) -> PyErr {
    match err {
        xla::Error::Tensor(e) => input_error(e),
        xla::Error::Signature(_)
        | xla::Error::Input(_)
        | xla::Error::Arity { .. }
        | xla::Error::DeviceMismatch
        | xla::Error::InvalidDevice(_) => PyValueError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

#[pyclass(module = "rivet", frozen)]
struct XlaClient(xla::XlaClient);

#[pyclass(module = "rivet", frozen)]
struct XlaExecutable {
    inner: xla::XlaExecutable,
    output: Structure,
}

#[pymethods]
impl XlaClient {
    #[staticmethod]
    fn cpu(py: Python<'_>) -> PyResult<Self> {
        py.detach(xla::XlaClient::cpu).map(Self).map_err(error)
    }

    #[staticmethod]
    #[pyo3(signature=(index=0))]
    fn cuda(py: Python<'_>, index: usize) -> PyResult<Self> {
        py.detach(|| xla::XlaClient::cuda(index))
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn platform_name(&self) -> PyResult<String> {
        self.0.platform_name().map_err(error)
    }

    fn compile(&self, program: &Bound<'_, PyAny>) -> PyResult<XlaExecutable> {
        let py = program.py();
        if let Ok(p) = program.extract::<PyRef<'_, Program>>() {
            let frozen = p.freeze()?;
            self.compile_frozen(py, &frozen)
        } else {
            self.compile_frozen(py, &*program.extract::<PyRef<'_, FrozenProgram>>()?)
        }
    }

    /// Compile standalone MLIR text. Inputs and results use CPU storage.
    fn compile_stablehlo(&self, py: Python<'_>, text: &str) -> PyResult<XlaExecutable> {
        let inner = py
            .detach(|| self.0.compile_stablehlo(text))
            .map_err(error)?;
        let output = if inner.outputs().len() == 1 {
            Structure::Single
        } else {
            Structure::Tuple
        };
        Ok(XlaExecutable { inner, output })
    }

    fn compile_frozen(&self, py: Python<'_>, program: &FrozenProgram) -> PyResult<XlaExecutable> {
        let inner = py
            .detach(|| self.0.compile_frozen(&program.inner))
            .map_err(error)?;
        Ok(XlaExecutable {
            inner,
            output: program.output,
        })
    }
}

#[pymethods]
impl XlaExecutable {
    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .inputs()
            .iter()
            .map(|s| spec_dict(py, s))
            .collect()
    }
    #[getter]
    fn outputs<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .outputs()
            .iter()
            .map(|s| spec_dict(py, s))
            .collect()
    }
    #[pyo3(signature=(*inputs))]
    fn run(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let xs = args(inputs)?;
        let ys = inputs.py().detach(|| self.inner.run(&xs)).map_err(error)?;
        self.output.pack(inputs.py(), ys)
    }
    #[pyo3(signature=(*inputs))]
    fn __call__(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.run(inputs)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<XlaClient>()?;
    m.add_class::<XlaExecutable>()
}
