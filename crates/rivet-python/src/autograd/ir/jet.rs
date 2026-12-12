//! Rebuild Taylor slots with the original PyTree codecs. All coefficient
//! arithmetic and graph transformations are performed in rivet-core.
use super::{PyExpr, PyProgram, PyTensor, TensorSpec, Tree, failure, trace_program};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyList, PyTuple},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(jet, m)?)?;
    m.add_function(wrap_pyfunction!(jet2, m)?)
}

fn series_tree(py: Python<'_>, t: &Tree, order: usize) -> Tree {
    fn replace(t: &mut Tree, order: usize) {
        match t {
            Tree::Tensor => *t = Tree::Tuple((0..order).map(|_| Tree::Tensor).collect()),
            Tree::Static(_) => (),
            Tree::List(xs) | Tree::Tuple(xs) => xs.iter_mut().for_each(|x| replace(x, order)),
            Tree::Dict { items, .. } => items.iter_mut().for_each(|(_, x)| replace(x, order)),
            Tree::Custom(node) => node.children.iter_mut().for_each(|x| replace(x, order)),
        }
    }
    let mut result = t.copy(py, false);
    replace(&mut result, order);
    result
}

#[pymethods]
impl PyProgram {
    /// Return a program on (primals, series). Each tensor leaf of the
    /// series is a tuple of terms from degree one to the supplied order.
    #[pyo3(signature=(order,*,factorial_scaled=true))]
    fn jet(&self, py: Python<'_>, order: usize, factorial_scaled: bool) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.jet(order, factorial_scaled))
            .map_err(failure)?;
        let pair =
            |tree: &Tree| Tree::Tuple(vec![tree.copy(py, true), series_tree(py, tree, order)]);
        Ok(Self {
            inner,
            input: pair(&self.input),
            output: pair(&self.output),
        })
    }
}

fn tuple<'py>(arg: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    if let Ok(t) = arg.cast::<PyTuple>() {
        Ok(t.clone())
    } else if let Ok(l) = arg.cast::<PyList>() {
        Ok(l.to_tuple())
    } else {
        Err(PyTypeError::new_err(
            "expected a tuple or list of Taylor arguments",
        ))
    }
}

/// Propagate a truncated Taylor series, one sequence per input tensor.
/// Scaled slots are the actual derivatives, unscaled slots divide by k!.
#[pyfunction(signature=(f,primals,series,*,factorial_scaled=true))]
fn jet<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    primals: &Bound<'py, PyAny>,
    series: &Bound<'py, PyAny>,
    factorial_scaled: bool,
) -> PyResult<Py<PyAny>> {
    let primals = tuple(primals)?;
    let series = tuple(series)?;
    if primals.is_empty() || primals.len() != series.len() {
        return Err(PyValueError::new_err(
            "expected one series per primal and at least one primal",
        ));
    }
    let terms = series
        .iter()
        .map(|s| tuple(&s))
        .collect::<PyResult<Vec<_>>>()?;
    let order = terms[0].len();
    if !terms.iter().all(|t| t.len() == order) {
        return Err(PyValueError::new_err("inconsistent Taylor orders"));
    }
    let specs = primals
        .iter()
        .map(|x| {
            if let Ok(expr) = x.cast::<PyExpr>() {
                Ok(expr.get().inner.spec().clone())
            } else {
                Ok(TensorSpec::of(&x.cast::<PyTensor>()?.get().inner))
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    let traced;
    let program = if let Ok(p) = f.cast::<PyProgram>() {
        p.get()
    } else {
        traced = trace_program(
            py,
            f,
            Tree::Tuple((0..specs.len()).map(|_| Tree::Tensor).collect()),
            &specs,
        )?;
        &traced
    };
    let inputs = PyTuple::new(py, [primals, PyTuple::new(py, terms)?])?;
    program
        .jet(py, order, factorial_scaled)?
        .__call__(py, &inputs)
}

/// Equivalent to jet(..., factorial_scaled=False).
#[pyfunction]
fn jet2<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    primals: &Bound<'py, PyAny>,
    series: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    jet(py, f, primals, series, false)
}
