use pyo3::{
    IntoPyObjectExt,
    exceptions::PyTypeError,
    types::{PyBool, PyFloat, PyInt, PyString},
};

use rivet_xla::{JitArg, JitOptions, StaticValue};

use crate::tensor::ir::xla::*;

fn value(x: &Bound<'_, PyAny>) -> PyResult<StaticValue> {
    Ok(if x.is_none() {
        StaticValue::None
    } else if x.is_instance_of::<PyBool>() {
        StaticValue::Bool(x.extract()?)
    } else if x.is_instance_of::<PyInt>() {
        StaticValue::Int(x.extract()?)
    } else if x.is_instance_of::<PyFloat>() {
        StaticValue::Float(x.extract::<f64>()?.to_bits())
    } else if x.is_instance_of::<PyString>() {
        StaticValue::String(x.extract()?)
    } else if let Ok(t) = x.cast::<PyTuple>() {
        StaticValue::Tuple(t.iter().map(|v| value(&v)).collect::<PyResult<_>>()?)
    } else {
        return Err(PyTypeError::new_err(
            "expected a Tensor, scalar or immutable static argument",
        ));
    })
}

#[derive(Clone, Default)]
pub(super) struct Selectors {
    indices: Vec<isize>,
    names: Vec<String>,
}

impl Selectors {
    pub(super) fn new(
        indices: Option<&Bound<'_, PyAny>>,
        names: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let indices = match indices {
            Some(i) if i.is_instance_of::<PyInt>() => vec![i.extract()?],
            Some(v) => v.extract()?,
            None => vec![],
        };
        let names = match names {
            Some(i) if i.is_instance_of::<PyString>() => vec![i.extract()?],
            Some(v) => v.extract()?,
            None => vec![],
        };
        Ok(Self { indices, names })
    }
    pub(super) fn empty(&self) -> bool {
        self.indices.is_empty() && self.names.is_empty()
    }
}

#[pyclass(frozen)]
struct Decorator {
    client: Option<rivet_xla::XlaClient>,
    selectors: Selectors,
}
#[pymethods]
impl Decorator {
    fn __call__(&self, f: &Bound<'_, PyAny>) -> PyResult<Jit> {
        let cache = self
            .client
            .clone()
            .map(rivet_xla::JitCache::new)
            .unwrap_or_default();
        Jit::new(f, cache, self.selectors.clone())
    }
}
pub(super) fn decorate(
    py: Python<'_>,
    client: Option<rivet_xla::XlaClient>,
    f: Option<&Bound<'_, PyAny>>,
    indices: Option<&Bound<'_, PyAny>>,
    names: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let decorator = Decorator {
        client,
        selectors: Selectors::new(indices, names)?,
    };
    if let Some(f) = f {
        decorator.__call__(f)?.into_py_any(py)
    } else {
        decorator.into_py_any(py)
    }
}

impl Jit {
    pub(super) fn mixed_call(
        &self,
        inputs: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = inputs.py();
        let mut options = JitOptions::default();
        let mut names = vec![];
        let (args, keywords) = if kwargs.is_some() || !self.selectors.empty() {
            // Normalize positional and keyword spellings before forming the cache key.
            if self.signature.get().is_none() {
                let signature = py
                    .import("inspect")?
                    .getattr("signature")?
                    .call1((self.f.bind(py),))?;
                let _ = self.signature.set(signature.unbind());
            }
            let signature = self.signature.get().expect("initialized").bind(py);
            let bound = signature.getattr("bind")?.call(inputs, kwargs)?;
            let positional = bound.getattr("args")?.cast_into::<PyTuple>()?;
            let keywords = bound.getattr("kwargs")?.cast_into::<PyDict>()?;
            let params = signature.getattr("parameters")?;
            let mut fixed = Vec::<String>::new();
            for p in params.call_method0("values")?.try_iter()? {
                let p = p?;
                if p.getattr("kind")?.extract::<usize>()? <= 1 {
                    fixed.push(p.getattr("name")?.extract()?);
                }
            }
            for i in 0..positional.len() {
                names.push(fixed.get(i).cloned().unwrap_or_else(|| format!("*{i}")));
            }
            for (name, _) in keywords.iter() {
                names.push(name.extract()?);
            }
            for name in &self.selectors.names {
                if !params.contains(name)? && !names.contains(name) {
                    return Err(PyValueError::new_err(format!(
                        "unknown static argument {name}"
                    )));
                }
                if names.contains(name) {
                    options.static_argnames.push(name.clone());
                }
            }
            for &num in &self.selectors.indices {
                let len = fixed.len().max(positional.len());
                let idx = if num < 0 {
                    len.checked_add_signed(num)
                } else {
                    Some(num as usize)
                }
                .filter(|&i| i < len)
                .ok_or_else(|| PyValueError::new_err("static_argnums out of range"))?;
                if idx < positional.len() {
                    options.static_argnums.push(idx);
                } else if let Some(name) = fixed.get(idx)
                    && names.contains(name)
                {
                    options.static_argnames.push(name.clone());
                }
            }
            (positional, keywords)
        } else {
            (inputs.clone(), PyDict::new(py))
        };
        if self.selectors.empty() && keywords.is_empty() {
            names.clear();
        }
        let npos = args.len();
        let mut values = Vec::new();
        let mut originals = Vec::new();
        for x in args.iter().chain(keywords.iter().map(|(_, v)| v)) {
            if let Ok(t) = x.cast::<PyTensor>() {
                values.push(JitArg::Tensor(t.get().inner.clone()));
                originals.push(None);
            } else {
                values.push(JitArg::Value(value(&x)?));
                originals.push(Some(x.unbind()));
            }
        }
        let mut callback_error = None;
        let result = py.detach(|| {
            self.cache.run_args(&values, &names, &options, |traced| {
                Python::attach(|py| -> PyResult<_> {
                    let mut positional = Vec::new();
                    let kw = PyDict::new(py);
                    for (i, x) in traced.iter().enumerate() {
                        let o = match x {
                            JitArg::Tensor(t) => PyTensor::from(t.clone()).into_py_any(py)?,
                            JitArg::Value(_) => originals[i]
                                .as_ref()
                                .expect("static argument")
                                .clone_ref(py),
                        };
                        if i < npos {
                            positional.push(o);
                        } else {
                            kw.set_item(&names[i], o)?;
                        }
                    }
                    let out = self
                        .f
                        .bind(py)
                        .call(PyTuple::new(py, positional)?, Some(&kw))?;
                    let (structure, values) = super::super::super::ad::unpack_output(&out)?;
                    Ok((values, structure))
                })
                .map_err(|e| {
                    callback_error = Some(e);
                    rivet_core::Error::Ir("JIT callback failed".into())
                })
            })
        });
        let (ys, output) = result.map_err(|e| callback_error.unwrap_or_else(|| error(e)))?;
        output.pack(py, ys)
    }
}
