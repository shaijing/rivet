//! Apply the same checked derivative to live expressions as to concrete
//! inputs. No derivative logic is implemented by the Python wrappers.
use super::{Argument, Expr, PyExpr, PyTensor, Tree, argument, failure};
use crate::autograd::Handle;
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyTuple,
};
use rivet_core::autograd::{ExprLinearMap, hessian_expr, linearize_expr};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Mapping>()?;
    m.add_function(wrap_pyfunction!(_expr_linearize, m)?)?;
    m.add_function(wrap_pyfunction!(linearize_expr_py, m)?)?;
    m.add_function(wrap_pyfunction!(hessian_expr_py, m)?)
}

fn wrap(py: Python<'_>, inner: Expr) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyExpr { inner })?.into_any())
}

fn extract(tree: &Bound<'_, PyAny>, anchor: Option<&Expr>) -> PyResult<(Tree, Vec<Expr>)> {
    let mut values = vec![];
    let spec = Tree::parse_with(tree, &mut values, &mut vec![], true, &mut |x| {
        if let Ok(e) = x.cast::<PyExpr>() {
            return Ok(Some(e.get().inner.clone()));
        }
        if let Ok(t) = x.cast::<PyTensor>() {
            let value = &t.get().inner;
            return match anchor {
                Some(a) => a.constant(value),
                None => Expr::capture(value),
            }
            .map(Some)
            .map_err(failure);
        }
        Ok(None)
    })?;
    Ok((spec, values))
}
fn rebuild(py: Python<'_>, spec: &Tree, values: Vec<Expr>, keep: bool) -> PyResult<Py<PyAny>> {
    let mut values = values.into_iter();
    let tree = spec.map(py, keep, &mut || {
        wrap(
            py,
            values
                .next()
                .ok_or_else(|| PyValueError::new_err("missing expression leaf"))?,
        )
    })?;
    if values.len() != 0 {
        return Err(PyValueError::new_err("extra expression leaves"));
    }
    Ok(tree)
}

#[pyclass(name = "ExprLinearMap", module = "rivet.autograd", frozen)]
struct Mapping {
    inner: Handle<ExprLinearMap>,
    anchor: Option<Expr>,
    input: Tree,
    output: Tree,
    positional: bool,
    original_positional: bool,
    targets: Vec<Expr>,
    results: Vec<Expr>,
}

impl Mapping {
    fn make(
        input: Tree,
        targets: Vec<Expr>,
        output: Tree,
        results: Vec<Expr>,
        positional: bool,
    ) -> PyResult<Self> {
        let inner = linearize_expr(&results, &targets).map_err(failure)?;
        Ok(Self {
            inner: Handle::new(inner),
            anchor: targets.first().or(results.first()).cloned(),
            input,
            output,
            positional,
            original_positional: false,
            targets,
            results,
        })
    }
    fn run(&self, py: Python<'_>, args: &Bound<'_, PyTuple>, once: bool) -> PyResult<Py<PyAny>> {
        let map = self.inner.get(once)?;
        let mut values = vec![];
        if self.positional {
            self.input
                .seeds_with(args.as_any(), &mut values, argument)?;
        } else {
            if args.len() != 1 {
                return Err(PyTypeError::new_err("expected one seed tree"));
            }
            self.input
                .seeds_with(&args.get_item(0)?, &mut values, argument)?;
        }
        let ds = values
            .into_iter()
            .map(|v| match v {
                Argument::Symbol(e) => Ok(e),
                Argument::Array(t) => match &self.anchor {
                    Some(a) => a.constant(&t),
                    None => Expr::capture(&t),
                },
            })
            .collect::<rivet_core::Result<Vec<_>>>()
            .map_err(failure)?;
        let out = map.apply(&ds).map_err(failure)?;
        rebuild(py, &self.output, out, false)
    }
    fn matrix(&self, py: Python<'_>, rows: Vec<Vec<Expr>>) -> PyResult<Py<PyAny>> {
        let mut rows = rows.into_iter();
        self.output.map(py, false, &mut || {
            rebuild(py, &self.input, rows.next().expect("row per output"), false)
        })
    }
}
#[pymethods]
impl Mapping {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }
    #[pyo3(signature=(*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.run(py, args, false)
    }
    #[pyo3(signature=(*args))]
    fn apply(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.run(py, args, false)
    }
    #[pyo3(signature=(*args))]
    fn apply_once(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.run(py, args, true)
    }
    fn transpose(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = self.inner.get(false)?.transpose().map_err(failure)?;
        Ok(Self {
            inner: Handle::new(inner),
            anchor: self.anchor.clone(),
            input: self.output.copy(py, false),
            output: self.input.copy(py, false),
            positional: self.original_positional,
            original_positional: self.positional,
            targets: vec![],
            results: vec![],
        })
    }
    #[pyo3(signature=(*,reverse=false,chunk_size=16))]
    fn jacobian(&self, py: Python<'_>, reverse: bool, chunk_size: usize) -> PyResult<Py<PyAny>> {
        self.matrix(
            py,
            self.inner
                .get(false)?
                .jacobian(reverse, chunk_size)
                .map_err(failure)?,
        )
    }
    fn _checked_transpose(&self, py: Python<'_>) -> PyResult<Self> {
        self.inner.get(false)?;
        let inner = rivet_core::autograd::linear_transpose_expr(&self.results, &self.targets)
            .map_err(failure)?;
        Ok(Self {
            inner: Handle::new(inner),
            anchor: self.anchor.clone(),
            input: self.output.copy(py, false),
            output: self.input.copy(py, false),
            positional: false,
            original_positional: self.positional,
            targets: vec![],
            results: vec![],
        })
    }
    fn _hvp(&self, py: Python<'_>, direction: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.inner.get(false)?;
        let [loss] = self.results.as_slice() else {
            return Err(PyValueError::new_err("expected a scalar loss"));
        };
        let mut vs = vec![];
        self.input.seeds_with(direction, &mut vs, argument)?;
        let ds = vs
            .into_iter()
            .map(|v| match v {
                Argument::Symbol(e) => Ok(e),
                Argument::Array(t) => loss.constant(&t),
            })
            .collect::<rivet_core::Result<Vec<_>>>()
            .map_err(failure)?;
        let out = rivet_core::autograd::hvp_expr(loss, &self.targets, &ds).map_err(failure)?;
        rebuild(py, &self.input, out, false)
    }
    fn _hessian(&self, py: Python<'_>, chunk_size: usize, max_bytes: usize) -> PyResult<Py<PyAny>> {
        self.inner.get(false)?;
        let mut blocks = hessian_expr(&self.results, &self.targets, chunk_size, max_bytes)
            .map_err(failure)?
            .into_iter()
            .flatten();
        self.output.map(py, false, &mut || {
            self.input.map(py, false, &mut || {
                rebuild(
                    py,
                    &self.input,
                    blocks.next().expect("one Hessian block"),
                    false,
                )
            })
        })
    }
}

#[pyfunction(name = "linearize_expr")]
fn linearize_expr_py(outputs: &Bound<'_, PyAny>, targets: &Bound<'_, PyAny>) -> PyResult<Mapping> {
    let (input, xs) = extract(targets, None)?;
    let (output, ys) = extract(outputs, xs.first())?;
    Mapping::make(input, xs, output, ys, false)
}
#[pyfunction(name="hessian_expr",signature=(outputs,targets,*,chunk_size=16,max_bytes=1073741824))]
fn hessian_expr_py(
    py: Python<'_>,
    outputs: &Bound<'_, PyAny>,
    targets: &Bound<'_, PyAny>,
    chunk_size: usize,
    max_bytes: usize,
) -> PyResult<Py<PyAny>> {
    linearize_expr_py(outputs, targets)?._hessian(py, chunk_size, max_bytes)
}

#[pyfunction]
fn _expr_linearize(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    params: &Bound<'_, PyAny>,
    positional: bool,
    has_aux: bool,
) -> PyResult<(Py<PyAny>, Mapping, Py<PyAny>)> {
    let (input, mut xs) = extract(params, None)?;
    for x in &mut xs {
        *x = x.reshape(&x.spec().shape).map_err(failure)?;
    }
    let args = rebuild(py, &input, xs.clone(), true)?;
    let y = if positional {
        f.call1(args.bind(py).cast::<PyTuple>()?)?
    } else {
        f.call1((args,))?
    };
    let (primary, aux) = if has_aux {
        let pair = y.cast_exact::<PyTuple>()?;
        if pair.len() != 2 {
            return Err(PyTypeError::new_err("has_aux=True requires a pair"));
        }
        let (tree, values) = extract(&pair.get_item(1)?, xs.first())?;
        let detached = values
            .iter()
            .map(Expr::stop_gradient)
            .collect::<rivet_core::Result<_>>()
            .map_err(failure)?;
        (pair.get_item(0)?, rebuild(py, &tree, detached, true)?)
    } else {
        (y, py.None())
    };
    let (output, ys) = extract(&primary, xs.first())?;
    Ok((
        primary.unbind(),
        Mapping::make(input, xs, output, ys, positional)?,
        aux,
    ))
}

#[pymethods]
impl PyExpr {
    #[staticmethod]
    fn capture(t: &PyTensor) -> PyResult<Self> {
        Ok(Self {
            inner: Expr::capture(&t.inner).map_err(failure)?,
        })
    }
}
