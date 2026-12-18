//! Python only adapts flat input and output structures. Rust owns the IR.
use super::{
    PyTensor,
    ad::{Callback, Structure, unpack},
    inference::{operand, spec_dict},
    input_error,
};
use pyo3::{
    prelude::*,
    types::{PyDict, PyString, PyTuple},
};
use rivet_core as core;

#[cfg(feature = "xla")]
mod xla;

#[pyclass(module = "rivet", unsendable, frozen)]
struct Program {
    inner: core::Program,
    output: Structure,
}

#[pyclass(module = "rivet", frozen)]
struct FrozenProgram {
    inner: core::FrozenProgram,
    output: Structure,
}

#[pyfunction]
fn make_ir(f: &Bound<'_, PyAny>, inputs: &Bound<'_, PyAny>) -> PyResult<Program> {
    let single = inputs.is_instance_of::<PyTensor>()
        || inputs.is_instance_of::<PyDict>()
        || (inputs.is_instance_of::<PyTuple>()
            && inputs.len()? == 2
            && inputs.get_item(1)?.is_instance_of::<PyString>());
    let specs = if single {
        vec![operand(inputs)?]
    } else {
        inputs
            .try_iter()?
            .map(|x| operand(&x?))
            .collect::<PyResult<Vec<_>>>()?
    };
    let mut cb = Callback::new(f);
    let result = core::make_ir(|xs| cb.call(xs), &specs);
    Ok(Program {
        inner: cb.finish(result)?,
        output: cb.output,
    })
}

fn args(inputs: &Bound<'_, PyTuple>) -> PyResult<Vec<core::Tensor>> {
    if inputs.len() == 1 {
        return Ok(unpack(&inputs.get_item(0)?)?.1);
    }
    Ok(unpack(inputs.as_any())?.1)
}

#[pymethods]
impl Program {
    fn stablehlo_ir(&self) -> PyResult<String> {
        self.inner.stablehlo_ir().map_err(input_error)
    }
    fn __str__(&self) -> String {
        self.inner.pliron_ir()
    }
    fn pliron_ir(&self) -> String {
        self.inner.pliron_ir()
    }
    fn verify(&self) -> PyResult<()> {
        self.inner.verify().map_err(input_error)
    }
    fn freeze(&self) -> PyResult<FrozenProgram> {
        Ok(FrozenProgram {
            inner: self.inner.freeze().map_err(input_error)?,
            output: self.output,
        })
    }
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
    fn eval(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.freeze()?.eval(inputs)
    }
    #[pyo3(signature=(*inputs))]
    fn __call__(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.eval(inputs)
    }
}
#[pymethods]
impl FrozenProgram {
    fn stablehlo_ir(&self) -> PyResult<String> {
        self.inner.stablehlo_ir().map_err(input_error)
    }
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
        self.inner.outputs().map(|s| spec_dict(py, s)).collect()
    }
    #[pyo3(signature=(*inputs))]
    fn eval(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let xs = args(inputs)?;
        let ys = inputs
            .py()
            .detach(|| self.inner.eval(&xs))
            .map_err(input_error)?;
        self.output.pack(inputs.py(), ys)
    }
    #[pyo3(signature=(*inputs))]
    fn __call__(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.eval(inputs)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "xla")]
    xla::register(m)?;
    m.add_class::<Program>()?;
    m.add_class::<FrozenProgram>()?;
    m.add_function(wrap_pyfunction!(make_ir, m)?)
}
