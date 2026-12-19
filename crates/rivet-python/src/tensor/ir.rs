//! Python only adapts flat input and nested output structures. Rust owns the IR.

use pyo3::{
    prelude::*,
    types::{PyDict, PyString, PyTuple},
};

use crate::tensor::ir::regions::{NestedRegion, RegionCapture, RegionSignature};
use crate::tensor::{
    PyTensor,
    ad::{Callback, Structure, unpack},
    inference::{operand, spec_dict},
    input_error,
};

mod regions;
mod xla;
#[pyclass(module = "rivet", unsendable, frozen)]
struct Program {
    inner: rivet_core::Program,
    output: Structure,
}

#[pyclass(module = "rivet", frozen)]
struct FrozenProgram {
    inner: rivet_core::FrozenProgram,
    output: Structure,
}

#[pyfunction]
fn make_ir(f: &Bound<'_, PyAny>, inputs: &Bound<'_, PyAny>) -> PyResult<Program> {
    let specs = input_specs(inputs)?;
    let mut cb = Callback::new(f);
    let result = rivet_core::make_ir(|xs| cb.call(xs), &specs);
    Ok(Program {
        inner: cb.finish(result)?,
        output: cb.output,
    })
}

fn input_specs(inputs: &Bound<'_, PyAny>) -> PyResult<Vec<rivet_core::TensorSpec>> {
    let single = inputs.is_instance_of::<PyTensor>()
        || inputs.is_instance_of::<PyDict>()
        || (inputs.is_instance_of::<PyTuple>()
            && inputs.len()? == 2
            && inputs.get_item(1)?.is_instance_of::<PyString>());
    if single {
        Ok(vec![operand(inputs)?])
    } else {
        inputs.try_iter()?.map(|x| operand(&x?)).collect()
    }
}

#[pyfunction]
fn trace_jit(f: &Bound<'_, PyAny>, inputs: &Bound<'_, PyAny>) -> PyResult<FrozenProgram> {
    let specs = input_specs(inputs)?;
    let mut cb = Callback::new(f);
    let result = rivet_core::ir::trace_jit(|xs| cb.call(xs), &specs);
    Ok(FrozenProgram {
        inner: cb.finish(result)?,
        output: cb.output,
    })
}

fn args(inputs: &Bound<'_, PyTuple>) -> PyResult<Vec<rivet_core::Tensor>> {
    if inputs.len() == 1 {
        return Ok(unpack(&inputs.get_item(0)?)?.1);
    }
    Ok(unpack(inputs.as_any())?.1)
}

pub(super) fn lowering(target: &str) -> PyResult<rivet_core::LoweringContext> {
    use rivet_core::LoweringTarget::*;
    Ok(rivet_core::LoweringContext {
        target: match target {
            "portable" => Portable,
            "cpu" => Cpu,
            "cuda" => Cuda,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "expected portable, cpu or cuda lowering target",
                ));
            }
        },
    })
}

#[pymethods]
impl Program {
    #[getter]
    fn regions(&self) -> PyResult<Vec<NestedRegion>> {
        Ok(self
            .inner
            .regions()
            .map_err(input_error)?
            .into_iter()
            .map(NestedRegion)
            .collect())
    }
    #[pyo3(signature=(*,target="portable"))]
    fn stablehlo_ir(&self, target: &str) -> PyResult<String> {
        self.inner
            .stablehlo_ir_with(lowering(target)?)
            .map_err(input_error)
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
            output: self.output.clone(),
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
    #[getter]
    fn regions(&self) -> Vec<NestedRegion> {
        self.inner.regions().into_iter().map(NestedRegion).collect()
    }
    #[pyo3(signature=(*,target="portable"))]
    fn stablehlo_ir(&self, target: &str) -> PyResult<String> {
        self.inner
            .stablehlo_ir_with(lowering(target)?)
            .map_err(input_error)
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
    xla::register(m)?;
    m.add_class::<NestedRegion>()?;
    m.add_class::<RegionCapture>()?;
    m.add_class::<RegionSignature>()?;
    m.add_class::<Program>()?;
    m.add_class::<FrozenProgram>()?;
    m.add_function(wrap_pyfunction!(trace_jit, m)?)?;
    m.add_function(wrap_pyfunction!(make_ir, m)?)
}
