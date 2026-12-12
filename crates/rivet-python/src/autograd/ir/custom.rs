//! Trace user rules once, retaining only checked Rust programs. Tensor
//! positions in residual trees turn into program outputs. Static metadata
//! and integer index tensors are rebuilt for the backward trace only.
use super::{Expr, Program, PyExpr, PyProgram, PyTensor, TensorSpec, Tree, failure, try_make_ir};
use crate::autograd::transforms::PyTangent;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyTuple,
};
use rivet_core::autograd::TransformError;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_custom_staged, m)?)
}

#[pymethods]
impl PyProgram {
    /// Attach a checked program taking flattened primals and directions.
    fn custom_jvp(&self, py: Python<'_>, rule: &Self) -> PyResult<Self> {
        let p = py
            .detach(|| self.inner.custom_jvp(&rule.inner))
            .map_err(failure)?;
        Ok(self.with_program(py, p))
    }
    /// Attach a checked program taking flattened primals and output seeds.
    #[pyo3(signature=(rule,*,supports_higher_order=false))]
    fn custom_vjp(
        &self,
        py: Python<'_>,
        rule: &Self,
        supports_higher_order: bool,
    ) -> PyResult<Self> {
        let p = py
            .detach(|| self.inner.custom_vjp(&rule.inner, supports_higher_order))
            .map_err(failure)?;
        Ok(self.with_program(py, p))
    }
}

fn trace(
    f: impl FnOnce(&[Expr]) -> PyResult<Vec<Expr>>,
    specs: &[TensorSpec],
) -> PyResult<Program> {
    try_make_ir(f, specs).map_err(|e| match e {
        TransformError::Callback(e) => e,
        TransformError::Core(e) => failure(e),
    })
}

fn wrap(py: Python<'_>, x: &Expr) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyExpr { inner: x.clone() })?.into_any())
}

fn tree_values(tree: &Tree, py: Python<'_>, xs: &[Expr]) -> PyResult<Py<PyAny>> {
    let mut xs = xs.iter();
    tree.map(py, true, &mut || {
        wrap(py, xs.next().expect("one expression per leaf"))
    })
}

fn as_expr(x: &Bound<'_, PyAny>, anchor: &Expr) -> PyResult<Expr> {
    if let Ok(e) = x.cast::<PyExpr>() {
        return Ok(e.get().inner.clone());
    }
    anchor
        .constant(&x.cast::<PyTensor>()?.get().inner)
        .map_err(failure)
}

fn tangent(value: &Bound<'_, PyAny>, anchor: &Expr, spec: &TensorSpec) -> PyResult<Expr> {
    if value.is_none()
        || value
            .cast::<PyTangent>()
            .is_ok_and(|v| v.get() == &PyTangent::Zero)
    {
        return anchor
            .bind(rivet_core::autograd::Primitive::Scalar(0., spec.dtype), &[])
            .and_then(|t| t.broadcast_as(&spec.shape))
            .map_err(failure);
    }
    as_expr(value, anchor)
}

type Arg = Option<Py<PyAny>>;

fn arguments<'py>(
    py: Python<'py>,
    args: &[Arg],
    xs: &[Expr],
    directions: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut values = xs.iter();
    let slots = args
        .iter()
        .map(|slot| match slot {
            Some(_) if directions => Ok(py.None()),
            Some(t) => Ok(t.clone_ref(py)),
            None => wrap(py, values.next().expect("one floating position")),
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, slots)
}

fn residual(tree: &Tree, py: Python<'_>, saved: &[Arg], values: &[Expr]) -> PyResult<Py<PyAny>> {
    let mut slots = saved.iter();
    let mut values = values.iter();
    tree.map(
        py,
        true,
        &mut || match slots.next().expect("one saved leaf") {
            Some(t) => Ok(t.clone_ref(py)),
            None => wrap(py, values.next().expect("one residual expression")),
        },
    )
}

fn pair<'py>(value: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let pair = value.cast_exact::<PyTuple>()?;
    if pair.len() != 2 {
        return Err(PyTypeError::new_err("expected a custom rule result pair"));
    }
    Ok((pair.get_item(0)?, pair.get_item(1)?))
}

#[pyfunction]
fn _custom_staged<'py>(
    py: Python<'py>,
    forward: &Bound<'py, PyAny>,
    derivative: &Bound<'py, PyAny>,
    higher: bool,
    args: &Bound<'py, PyTuple>,
    reverse: bool,
) -> PyResult<Py<PyAny>> {
    let anchor = args
        .iter()
        .find_map(|x| x.cast::<PyExpr>().ok().map(|e| e.get().inner.clone()))
        .ok_or_else(|| PyValueError::new_err("expected an expression"))?;
    let mut inputs = Vec::new();
    let mut slots = Vec::new();
    for x in args.iter() {
        if x.cast::<PyTensor>()
            .is_ok_and(|t| t.get().inner.dtype().is_int())
        {
            slots.push(Some(x.unbind()));
        } else {
            inputs.push(as_expr(&x, &anchor)?);
            slots.push(None);
        }
    }
    let specs = inputs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
    let mut output = None;
    let mut saved = None;
    let mut saved_slots = Vec::new();
    let mut count = 0;
    let combined = trace(
        |xs| {
            let raw = forward.call1(arguments(py, &slots, xs, false)?)?;
            let (primary, aux) = if reverse {
                let (y, r) = pair(&raw)?;
                (y, Some(r))
            } else {
                (raw, None)
            };
            let mut values = Vec::new();
            output = Some(Tree::parse_with(
                &primary,
                &mut values,
                &mut vec![],
                false,
                &mut |x| {
                    if x.is_instance_of::<PyExpr>() || x.is_instance_of::<PyTensor>() {
                        return as_expr(x, &xs[0]).map(Some);
                    }
                    Ok(None)
                },
            )?);
            count = values.len();
            if let Some(r) = aux {
                saved = Some(Tree::parse_with(
                    &r,
                    &mut saved_slots,
                    &mut vec![],
                    true,
                    &mut |x| {
                        if x.cast::<PyTensor>()
                            .is_ok_and(|t| t.get().inner.dtype().is_int())
                        {
                            return Ok(Some(Some(x.clone().unbind())));
                        }
                        if x.is_instance_of::<PyExpr>() || x.is_instance_of::<PyTensor>() {
                            values.push(as_expr(x, &xs[0])?);
                            return Ok(Some(None));
                        }
                        Ok(None)
                    },
                )?)
            }
            Ok(values)
        },
        &specs,
    )?;
    let output = output.expect("traced result");
    if count == 0 {
        return Err(PyValueError::new_err("expected at least one custom result"));
    }
    let primal = if reverse {
        rivet_core::autograd::make_ir(|xs| Ok(combined.replay(xs)?[..count].to_vec()), &specs)
            .map_err(failure)?
            .pruned()
    } else {
        combined.clone()
    };
    let outputs = primal.output_specs();
    let n = specs.len();
    let mut signature = specs.clone();
    signature.extend_from_slice(if reverse { &outputs } else { &specs });
    let rule = trace(
        |xs| {
            if let Some(saved) = &saved {
                let all = combined.replay(&xs[..n]).map_err(failure)?;
                let residual = residual(saved, py, &saved_slots, &all[count..])?;
                let seeds = tree_values(&output, py, &xs[n..])?;
                let raw = derivative.call1((residual, seeds))?;
                let results = if raw.is_none()
                    || raw.is_instance_of::<PyExpr>()
                    || raw.is_instance_of::<PyTensor>()
                    || raw.is_instance_of::<PyTangent>()
                {
                    vec![raw]
                } else {
                    raw.try_iter()?.collect::<PyResult<Vec<_>>>()?
                };
                if results.len() != slots.len() {
                    return Err(PyValueError::new_err(
                        "expected one cotangent per custom input",
                    ));
                }
                let mut gradients = vec![];
                for (slot, value) in slots.iter().zip(results) {
                    if slot.is_some() {
                        if !value.is_none() {
                            return Err(PyValueError::new_err("integer cotangent must be None"));
                        }
                    } else {
                        gradients.push(tangent(&value, &xs[0], &specs[gradients.len()])?)
                    }
                }
                Ok(gradients)
            } else {
                let p = arguments(py, &slots, &xs[..n], false)?;
                let d = arguments(py, &slots, &xs[n..], true)?;
                let result = derivative.call1((p, d))?;
                let (value, tangent_tree) = pair(&result)?;
                let mut leaves = Vec::new();
                output.seeds_with(&value, &mut leaves, |x| Ok(x.clone().unbind()))?;
                for (x, spec) in leaves.iter().zip(&outputs) {
                    if as_expr(x.bind(py), &xs[0])?.spec() != spec {
                        return Err(PyValueError::new_err(
                            "custom JVP primal signature mismatch",
                        ));
                    }
                }
                leaves.clear();
                output.seeds_with(&tangent_tree, &mut leaves, |x| Ok(x.clone().unbind()))?;
                leaves
                    .iter()
                    .zip(&outputs)
                    .map(|(v, s)| tangent(v.bind(py), &xs[0], s))
                    .collect()
            }
        },
        &signature,
    )?;
    let checked = if reverse {
        primal.custom_vjp(&rule, higher)
    } else {
        primal.custom_jvp(&rule)
    }
    .map_err(failure)?;
    tree_values(&output, py, &checked.replay(&inputs).map_err(failure)?)
}

#[pymethods]
impl PyExpr {
    fn zeros_like(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.zeros_like().map_err(failure)?,
        })
    }
    fn ones_like(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.ones_like().map_err(failure)?,
        })
    }
}
