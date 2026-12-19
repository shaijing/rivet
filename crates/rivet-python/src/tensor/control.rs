//! Python callbacks trace tensor regions once. The resulting programs
//! contain tensor operands and never retain a Python callback.

use std::cell::RefCell;

use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyTuple,
};

use rivet_core::{LoopBound, LoopOptions, ScanOptions, Tensor, WhileOptions};

use crate::tensor::{PyTensor, input_error, tree::Tree};

#[derive(Default)]
struct Callbacks(RefCell<Option<PyErr>>);

impl Callbacks {
    fn trace<T>(&self, f: impl FnOnce(Python<'_>) -> PyResult<T>) -> rivet_core::Result<T> {
        Python::attach(f).map_err(|error| {
            self.0.replace(Some(error));
            rivet_core::Error::InvalidArgument {
                op: "control flow",
                reason: "callback failed",
            }
        })
    }

    fn finish<T>(self, result: rivet_core::Result<T>) -> PyResult<T> {
        result.map_err(|error| self.0.into_inner().unwrap_or_else(|| input_error(error)))
    }
}

fn bound(x: &Bound<'_, PyAny>) -> PyResult<LoopBound> {
    if let Ok(t) = x.extract::<PyRef<'_, PyTensor>>() {
        Ok(LoopBound::Dynamic(t.inner.clone()))
    } else {
        Ok(LoopBound::Static(x.extract::<i64>()?))
    }
}

/// Trace both branches and execute the branch selected by a scalar U8 tensor.
/// Both branches receive the same operands and return matching tensor trees.
#[pyfunction]
#[pyo3(signature=(pred, true_fun, false_fun, *operands))]
fn cond(
    py: Python<'_>,
    pred: &PyTensor,
    true_fun: Py<PyAny>,
    false_fun: Py<PyAny>,
    operands: &Bound<'_, PyTuple>,
) -> PyResult<Py<PyAny>> {
    let args = operands.clone().unbind();
    let (tree, values) = py.detach(move || {
        let callbacks = Callbacks::default();
        let output = RefCell::new(None);
        let trace = |f: &Py<PyAny>| {
            callbacks.trace(|py| {
                let value = f.bind(py).call1(args.bind(py))?;
                let (tree, values) = Tree::read(&value)?;
                if output.borrow().as_ref().is_some_and(|old| old != &tree) {
                    return Err(PyValueError::new_err(
                        "cond branches must return the same structure",
                    ));
                }
                output.replace(Some(tree));
                Ok(values)
            })
        };
        let result = rivet_core::cond(&pred.inner, || trace(&true_fun), || trace(&false_fun));
        let values = callbacks.finish(result)?;
        Ok::<_, PyErr>((
            output
                .into_inner()
                .ok_or_else(|| PyValueError::new_err("missing branch signature"))?,
            values,
        ))
    })?;
    tree.pack(py, &values)
}

/// Iterate while cond_fun returns a nonzero scalar U8 tensor. The body must
/// preserve the structure and tensor signatures of init. max_steps is an
/// optional runtime limit. Reverse mode uses binary checkpointing when
/// max_steps is omitted or checkpoint is enabled.
#[pyfunction]
#[pyo3(signature=(cond_fun, body_fun, init, *, max_steps=None, checkpoint=false))]
fn while_loop(
    py: Python<'_>,
    cond_fun: Py<PyAny>,
    body_fun: Py<PyAny>,
    init: &Bound<'_, PyAny>,
    max_steps: Option<usize>,
    checkpoint: bool,
) -> PyResult<Py<PyAny>> {
    let (tree, initial) = Tree::read(init)?;
    let values = py.detach(|| {
        let callbacks = Callbacks::default();
        let result = rivet_core::while_loop(
            |carry: &Vec<Tensor>| {
                callbacks.trace(|py| {
                    let predicate = cond_fun.bind(py).call1((tree.pack(py, carry)?,))?;
                    Ok(predicate.extract::<PyRef<'_, PyTensor>>()?.inner.clone())
                })
            },
            |carry| {
                callbacks.trace(|py| {
                    let next = body_fun.bind(py).call1((tree.pack(py, carry)?,))?;
                    tree.values(&next)
                })
            },
            &initial,
            WhileOptions {
                max_steps,
                checkpoint,
            },
        );
        callbacks.finish(result)
    })?;
    tree.pack(py, &values)
}

/// Apply body_fun(index, carry) for lower <= index < upper. Tensor bounds
/// are dynamic, while Python integers specialize the loop length. Dynamic
/// ranges support reverse mode with or without an explicit max_steps.
#[pyfunction]
#[pyo3(signature=(lower, upper, body_fun, init, *, max_steps=None, unroll=1, checkpoint=false))]
fn fori_loop(
    py: Python<'_>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    body_fun: Py<PyAny>,
    init: &Bound<'_, PyAny>,
    max_steps: Option<usize>,
    unroll: usize,
    checkpoint: bool,
) -> PyResult<Py<PyAny>> {
    let (lower, upper) = (bound(lower)?, bound(upper)?);
    let (tree, initial) = Tree::read(init)?;
    let values = py.detach(|| {
        let callbacks = Callbacks::default();
        let result = rivet_core::fori_loop(
            lower,
            upper,
            |index, carry: &Vec<Tensor>| {
                callbacks.trace(|py| {
                    let next = body_fun
                        .bind(py)
                        .call1((PyTensor::from(index.clone()), tree.pack(py, carry)?))?;
                    tree.values(&next)
                })
            },
            &initial,
            LoopOptions {
                max_steps,
                unroll,
                checkpoint,
            },
        );
        callbacks.finish(result)
    })?;
    tree.pack(py, &values)
}

/// Scan f(carry, item) over the leading dimension of xs. Return final
/// carry and the tree of stacked outputs. Pass length when xs is None.
#[pyfunction]
#[pyo3(signature=(f, init, xs=None, *, length=None, reverse=false, unroll=1, checkpoint=false))]
fn scan(
    py: Python<'_>,
    f: Py<PyAny>,
    init: &Bound<'_, PyAny>,
    xs: Option<&Bound<'_, PyAny>>,
    length: Option<usize>,
    reverse: bool,
    unroll: usize,
    checkpoint: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (tree, initial) = Tree::read(init)?;
    let (items, inputs) = xs
        .map(Tree::read)
        .transpose()?
        .unwrap_or((Tree::None, Vec::new()));
    let (final_values, history, output) = py.detach(|| {
        let callbacks = Callbacks::default();
        let mut output = None;
        let result = rivet_core::scan(
            |carry: &Vec<Tensor>, item: &Vec<Tensor>| {
                callbacks.trace(|py| {
                    let result = f
                        .bind(py)
                        .call1((tree.pack(py, carry)?, items.pack(py, item)?))?;
                    let pair = result.cast::<PyTuple>()?;
                    if pair.len() != 2 {
                        return Err(PyTypeError::new_err(
                            "scan body must return (carry, output)",
                        ));
                    }
                    let next = tree.values(&pair.get_item(0)?)?;
                    let (out, values) = Tree::read(&pair.get_item(1)?)?;
                    output = Some(out);
                    Ok((next, values))
                })
            },
            &initial,
            &inputs,
            ScanOptions {
                length,
                reverse,
                unroll,
                checkpoint,
            },
        );
        let (values, history) = callbacks.finish(result)?;
        Ok::<_, PyErr>((
            values,
            history,
            output.ok_or_else(|| PyValueError::new_err("missing scan signature"))?,
        ))
    })?;
    Ok((tree.pack(py, &final_values)?, output.pack(py, &history)?))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cond, m)?)?;
    m.add_function(wrap_pyfunction!(while_loop, m)?)?;
    m.add_function(wrap_pyfunction!(fori_loop, m)?)?;
    m.add_function(wrap_pyfunction!(scan, m)?)
}
