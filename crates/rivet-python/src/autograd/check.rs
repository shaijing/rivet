//! Python container conversion for the core finite-difference checks.
use super::tree::Tree;
use crate::error::to_py_err;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList, PyTuple},
};
use rivet_core::{
    Tensor,
    autograd::{GradCheckOptions, NonSmooth, TransformError, try_gradcheck, try_gradgradcheck},
};
use std::cell::OnceCell;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gradcheck, m)?)?;
    m.add_function(wrap_pyfunction!(gradgradcheck, m)?)
}

fn options(args: Option<&Bound<'_, PyDict>>) -> PyResult<GradCheckOptions> {
    let mut opts = GradCheckOptions::default();
    if let Some(args) = args {
        for (key, value) in args {
            match key.extract::<&str>()? {
                "step" => opts.step = value.extract()?,
                "rtol" => opts.rtol = value.extract()?,
                "atol" => opts.atol = value.extract()?,
                "nonsmooth" => {
                    opts.nonsmooth = match value.extract::<&str>()? {
                        "strict" => NonSmooth::Strict,
                        "central" => NonSmooth::Central,
                        "subgradient" => NonSmooth::Subgradient,
                        _ => {
                            return Err(PyValueError::new_err(
                                "nonsmooth must be strict, central or subgradient",
                            ));
                        }
                    }
                }
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "unexpected gradient check argument {other:?}"
                    )));
                }
            }
        }
    }
    Ok(opts)
}

fn check(
    py: Python<'_>,
    f: Py<PyAny>,
    inputs: &Bound<'_, PyAny>,
    directions: Option<&Bound<'_, PyAny>>,
    seeds: Option<&Bound<'_, PyAny>>,
    opts: GradCheckOptions,
    second: bool,
) -> PyResult<bool> {
    let mut xs = Vec::new();
    let input = Tree::extract(inputs, &mut xs, &mut Vec::new())?;
    let mut vs = Vec::new();
    if let Some(d) = directions {
        input.seeds(d, &mut vs)?;
    }
    let mut gs = Vec::new();
    let output = OnceCell::new();
    if let Some(g) = seeds {
        let spec = Tree::extract(g, &mut gs, &mut Vec::new())?;
        if gs.is_empty() {
            return Err(PyValueError::new_err(
                "seeds must contain at least one tensor",
            ));
        }
        output.set(spec).ok();
    }
    py.detach(move || {
        let evaluate = |args: &[Tensor]| -> PyResult<Vec<Tensor>> {
            Python::attach(|py| {
                let values = input.rebuild(py, &mut args.iter().cloned())?;
                let params = values.bind(py);
                let callback = f.bind(py);
                let result = if let Ok(t) = params.cast::<PyTuple>() {
                    callback.call1(t)?
                } else if let Ok(list) = params.cast::<PyList>() {
                    callback.call1(list.to_tuple())?
                } else {
                    callback.call1((params,))?
                };
                let mut leaves = Vec::new();
                if let Some(spec) = output.get() {
                    spec.seeds(&result, &mut leaves)?;
                } else {
                    let spec = Tree::extract(&result, &mut leaves, &mut Vec::new())?;
                    output.set(spec).ok();
                }
                Ok(leaves)
            })
        };
        if second {
            try_gradgradcheck(evaluate, &xs, &vs, &gs, opts)
        } else {
            try_gradcheck(evaluate, &xs, &vs, &gs, opts)
        }
    })
    .map_err(|e| match e {
        TransformError::Callback(err) => err,
        TransformError::Core(err @ rivet_core::Error::InvalidArgument { .. }) => {
            PyValueError::new_err(err.to_string())
        }
        TransformError::Core(err) => to_py_err(err),
    })
}

/// Compare a VJP with directional differences. Omitted directions or seeds
/// select the complete coordinate basis. The defaults target float64.
#[pyfunction(signature=(f,inputs,*,directions=None,seeds=None,**kwargs),
    text_signature="(f, inputs, *, directions=None, seeds=None, step=1e-6, rtol=1e-5, atol=1e-7, nonsmooth='strict')")]
fn gradcheck(
    py: Python<'_>,
    f: Py<PyAny>,
    inputs: &Bound<'_, PyAny>,
    directions: Option<&Bound<'_, PyAny>>,
    seeds: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<bool> {
    check(py, f, inputs, directions, seeds, options(kwargs)?, false)
}

/// Check the VJP's derivatives in the input values and the incoming seeds.
#[pyfunction(signature=(f,inputs,*,directions=None,seeds=None,**kwargs),
    text_signature="(f, inputs, *, directions=None, seeds=None, step=1e-6, rtol=1e-5, atol=1e-7, nonsmooth='strict')")]
fn gradgradcheck(
    py: Python<'_>,
    f: Py<PyAny>,
    inputs: &Bound<'_, PyAny>,
    directions: Option<&Bound<'_, PyAny>>,
    seeds: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<bool> {
    check(py, f, inputs, directions, seeds, options(kwargs)?, true)
}
