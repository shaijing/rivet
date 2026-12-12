//! Freeze residual containers at forward time and retain only the callback
//! needed to evaluate subsequent derivatives.
use super::{callback_error, tree::Tree};
use crate::{error::to_py_err as core_error, tensor::PyTensor};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::PyTuple,
};
use rivet_core::{
    DType, Result, Shape, Tensor,
    autograd::{CustomJvp, CustomVjp, custom_jvp, custom_vjp, is_grad_enabled},
};
use std::sync::{Arc, Mutex, OnceLock};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_custom_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(_custom_jvp, m)?)
}

struct Residual {
    tree: Tree,
    tensors: Vec<Tensor>,
}

struct Structure {
    tree: Tree,
    leaves: Vec<(DType, Shape)>,
}

struct Callbacks {
    forward: Mutex<Option<Py<PyAny>>>,
    derivative: Py<PyAny>,
    output: Arc<OnceLock<Structure>>,
    higher: bool,
}

fn arguments<'py>(py: Python<'py>, inputs: &[Tensor]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, inputs.iter().cloned().map(PyTensor::from))
}

impl Callbacks {
    fn invoke<'py>(&self, py: Python<'py>, inputs: &[Tensor]) -> PyResult<Bound<'py, PyAny>> {
        let f = self
            .forward
            .lock()
            .map_err(|_| PyRuntimeError::new_err("custom forward callback lock poisoned"))?
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("custom forward was already evaluated"))?;
        f.bind(py).call1(arguments(py, inputs)?)
    }

    fn outputs(&self, obj: &Bound<'_, PyAny>) -> PyResult<Vec<Tensor>> {
        let mut values = Vec::new();
        let tree = Tree::extract(obj, &mut values, &mut Vec::new())?;
        let leaves = values
            .iter()
            .map(|v| (v.dtype(), v.shape().clone()))
            .collect();
        self.output
            .set(Structure { tree, leaves })
            .map_err(|_| PyRuntimeError::new_err("duplicate custom forward"))?;
        Ok(values)
    }
}

fn pair<'py>(
    obj: &Bound<'py, PyAny>,
    expected: &'static str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let pair = obj
        .cast_exact::<PyTuple>()
        .ok()
        .filter(|t| t.len() == 2)
        .ok_or_else(|| PyTypeError::new_err(expected))?;
    Ok((pair.get_item(0)?, pair.get_item(1)?))
}

impl CustomVjp for Callbacks {
    type Saved = Residual;
    fn forward(&self, inputs: &[Tensor]) -> Result<(Vec<Tensor>, Residual)> {
        Python::attach(|py| -> PyResult<_> {
            let (value, saved) = pair(
                &self.invoke(py, inputs)?,
                "custom_vjp forward must return (output, saved)",
            )?;
            let mut tensors = Vec::new();
            let tree = Tree::primal(&saved, &mut tensors)?;
            // A first-order residual cannot keep an unrelated captured graph.
            if !is_grad_enabled() {
                for tensor in &mut tensors {
                    if tensor.requires_grad() {
                        *tensor = tensor.detach();
                    }
                }
            }
            Ok((self.outputs(&value)?, Residual { tree, tensors }))
        })
        .map_err(callback_error)
    }

    fn backward(&self, saved: &Residual, seeds: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        Python::attach(|py| -> PyResult<_> {
            let signature = self.output.get().expect("validated custom forward");
            let seed = signature.tree.rebuild(py, &mut seeds.iter().cloned())?;
            let residual = saved.tree.rebuild(py, &mut saved.tensors.iter().cloned())?;
            let answer = self.derivative.bind(py).call1((residual, seed))?;
            if answer.is_none() {
                return Ok(vec![None]);
            }
            if let Ok(t) = answer.cast::<PyTensor>() {
                return Ok(vec![Some(t.get().inner.clone())]);
            }
            let gradients = answer.extract::<Vec<Option<Py<PyTensor>>>>()?;
            Ok(gradients
                .into_iter()
                .map(|t| t.map(|x| x.get().inner.clone()))
                .collect())
        })
        .map_err(callback_error)
    }

    fn supports_higher_order(&self) -> bool {
        self.higher
    }
    fn saved_bytes(&self, saved: &Residual) -> usize {
        saved
            .tensors
            .iter()
            .map(Tensor::logical_bytes)
            .fold(0usize, usize::saturating_add)
    }
}

impl CustomJvp for Callbacks {
    fn forward(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        Python::attach(|py| self.outputs(&self.invoke(py, inputs)?)).map_err(callback_error)
    }

    fn jvp(&self, primals: &[Tensor], directions: &[Tensor]) -> Result<Vec<Tensor>> {
        Python::attach(|py| -> PyResult<_> {
            // Rust linear programs take only differentiable slots. Restore
            // integer parameter positions in the Python argument tuple.
            let mut floating = directions.iter();
            let tangents = PyTuple::new(
                py,
                primals.iter().map(|x| {
                    (!x.dtype().is_int()).then(|| {
                        PyTensor::from(floating.next().expect("floating direction").clone())
                    })
                }),
            )?;
            let result = self
                .derivative
                .bind(py)
                .call1((arguments(py, primals)?, tangents))?;
            let (value, tangent) = pair(
                &result,
                "custom_jvp rule must return (output, tangent_output)",
            )?;
            let signature = self.output.get().expect("validated custom forward");
            let mut leaves = Vec::with_capacity(signature.leaves.len());
            signature.tree.seeds(&value, &mut leaves)?;
            for (i, (t, (dtype, shape))) in leaves.iter().zip(&signature.leaves).enumerate() {
                if t.dtype() != *dtype || t.shape() != shape {
                    return Err(PyValueError::new_err(format!(
                        "custom_jvp primal output {i} expected {:?} {}, got {:?} {}",
                        shape.dims(),
                        dtype.name(),
                        t.dims(),
                        t.dtype().name()
                    )));
                }
            }
            leaves.clear();
            signature.tree.seeds(&tangent, &mut leaves)?;
            Ok(leaves)
        })
        .map_err(callback_error)
    }
}

fn evaluate(
    py: Python<'_>,
    forward: Py<PyAny>,
    derivative: Py<PyAny>,
    higher: bool,
    args: &Bound<'_, PyTuple>,
    reverse: bool,
) -> PyResult<Py<PyAny>> {
    let inputs = args
        .iter()
        .map(|a| Ok(a.cast::<PyTensor>()?.get().inner.clone()))
        .collect::<PyResult<Vec<_>>>()?;
    let output = Arc::new(OnceLock::new());
    let rule = Callbacks {
        forward: Mutex::new(Some(forward)),
        derivative,
        output: output.clone(),
        higher,
    };
    let values = py
        .detach(move || {
            if reverse {
                custom_vjp(rule, &inputs)
            } else {
                custom_jvp(rule, &inputs)
            }
        })
        .map_err(core_error)?;
    output
        .get()
        .expect("successful custom forward")
        .tree
        .rebuild(py, &mut values.into_iter())
}

#[pyfunction]
fn _custom_vjp(
    py: Python<'_>,
    forward: Py<PyAny>,
    backward: Py<PyAny>,
    higher: bool,
    args: &Bound<'_, PyTuple>,
) -> PyResult<Py<PyAny>> {
    evaluate(py, forward, backward, higher, args, true)
}

#[pyfunction]
fn _custom_jvp(
    py: Python<'_>,
    forward: Py<PyAny>,
    jvp: Py<PyAny>,
    args: &Bound<'_, PyTuple>,
) -> PyResult<Py<PyAny>> {
    evaluate(py, forward, jvp, false, args, false)
}
