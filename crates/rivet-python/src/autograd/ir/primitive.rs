//! Direct access to the same primitives used by Expr.bind and Program.run.
use super::{PyTensor, PyTensorSpec, dtype_from_name, invalid, operands};
use crate::random::PyRandomKey;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};
use rivet_core::autograd::{IndexAction, Primitive, RandomDraw, TensorSpec};

/// A typed IR operation. Supply axes explicitly for reductions and permutations.
/// Primitive axes and shapes are concrete, unlike Expr's signed indexing syntax.
#[pyclass(name = "Primitive", module = "rivet.autograd", frozen)]
pub(crate) struct PyPrimitive {
    pub(crate) inner: Primitive,
}

#[pymethods]
impl PyPrimitive {
    #[new]
    #[pyo3(signature=(name, *, value=None, dtype=None, exponent=None, axes=None, keepdim=None, shape=None, indexes=None, dim=None, zero_base=None,key=None,order=None,a=None,b=None,s=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: &str,
        value: Option<&Bound<'_, PyAny>>,
        dtype: Option<&str>,
        exponent: Option<f64>,
        axes: Option<Vec<usize>>,
        keepdim: Option<bool>,
        shape: Option<Vec<usize>>,
        indexes: Option<&PyTensor>,
        dim: Option<usize>,
        zero_base: Option<bool>,
        key: Option<&PyRandomKey>,
        order: Option<u32>,
        a: Option<f64>,
        b: Option<f64>,
        s: Option<f64>,
    ) -> PyResult<Self> {
        use Primitive::*;
        let missing = |field: &str| PyValueError::new_err(format!("{name} requires {field}"));
        let indexed_add = matches!(name, "index_add" | "scatter_add");
        let schema = rivet_core::OpKind::from_name(name)
            .filter(|k| k.name() == name && (k.is_primitive() || k.is_ir_only()))
            .map(|k| k.schema_ref());
        macro_rules! unexpected {
            ($($arg:ident),*) => {false $(|| ($arg.is_some() && !schema.is_some_and(|s|s.has_attribute(stringify!($arg)))))*};
        }
        if unexpected!(
            value, dtype, order, a, b, s, key, exponent, axes, keepdim, shape, indexes, dim,
            zero_base
        ) {
            return Err(PyValueError::new_err(format!(
                "unexpected options for primitive {name:?}"
            )));
        }
        let inner = match name {
            "device_copy" => DeviceCopy(super::device_from_name(
                &value.ok_or_else(|| missing("value"))?.extract::<String>()?,
            )?),
            "factor" | "factor_jvp" | "factor_vjp" => {
                let function = value.ok_or_else(|| missing("value"))?.extract::<String>()?;
                let f = rivet_core::ir::MatrixFunction::parse(&function).map_err(invalid)?;
                match name {
                    "factor" => Factor(f),
                    "factor_jvp" => FactorJvp(f),
                    _ => FactorVjp(f),
                }
            }
            "random_uniform" | "random_normal" => {
                let key = key.ok_or_else(|| missing("key"))?.0;
                let dtype = dtype_from_name(dtype.unwrap_or("float32"))?;
                let spec = TensorSpec::new(
                    shape.ok_or_else(|| missing("shape"))?,
                    dtype,
                    rivet_core::Device::Cpu,
                )
                .map_err(invalid)?;
                Random(if name == "random_uniform" {
                    RandomDraw::uniform(key, spec)
                } else {
                    RandomDraw::normal(key, spec)
                })
            }
            "constant" => Constant(
                value
                    .ok_or_else(|| missing("value"))?
                    .cast::<PyTensor>()?
                    .get()
                    .inner
                    .clone(),
            ),
            "scalar" => Scalar(
                value.ok_or_else(|| missing("value"))?.extract()?,
                dtype_from_name(dtype.unwrap_or("float64"))?,
            ),
            "index_add" | "scatter_add" | "index_select" | "gather" => {
                let action = IndexAction::new(
                    &shape.ok_or_else(|| missing("shape"))?.into(),
                    &indexes.ok_or_else(|| missing("indexes"))?.inner,
                    dim.ok_or_else(|| missing("dim"))?,
                    matches!(name, "index_select" | "index_add"),
                )
                .map_err(invalid)?;
                if !indexed_add {
                    Index(action)
                } else if zero_base.unwrap_or(false) {
                    Index(action.transpose())
                } else {
                    IndexedAdd(action.transpose())
                }
            }
            "betainc" | "beta_density" => {
                let op = rivet_core::Special::betainc(
                    a.ok_or_else(|| missing("a"))?,
                    b.ok_or_else(|| missing("b"))?,
                )
                .map_err(invalid)?;
                if name == "beta_density"
                    && let rivet_core::Special::Betainc(shape) = op
                {
                    Special(rivet_core::Special::BetaDensity(shape))
                } else {
                    Special(op)
                }
            }
            "zeta" => {
                Special(rivet_core::Special::zeta(s.ok_or_else(|| missing("s"))?).map_err(invalid)?)
            }
            "bessel_jn" | "bessel_yn" => {
                let order = u16::try_from(order.ok_or_else(|| missing("order"))?)
                    .map_err(|_| PyValueError::new_err("Bessel order must fit u16"))?;
                Special(if name == "bessel_jn" {
                    rivet_core::Special::BesselJn(order)
                } else {
                    rivet_core::Special::BesselYn(order)
                })
            }
            "polygamma" => Special(rivet_core::Special::Polygamma(
                order.ok_or_else(|| missing("order"))?,
            )),
            "powf" => Powf(exponent.ok_or_else(|| missing("exponent"))?),
            "sum" => Sum(
                axes.ok_or_else(|| missing("axes"))?,
                keepdim.unwrap_or(false),
            ),
            "min" => Min(
                axes.ok_or_else(|| missing("axes"))?,
                keepdim.unwrap_or(false),
            ),
            "max" => Max(
                axes.ok_or_else(|| missing("axes"))?,
                keepdim.unwrap_or(false),
            ),
            "mean" => Mean(
                axes.ok_or_else(|| missing("axes"))?,
                keepdim.unwrap_or(false),
            ),
            "reshape" => Reshape(shape.ok_or_else(|| missing("shape"))?.into()),
            "permute" => Permute(axes.ok_or_else(|| missing("axes"))?),
            "broadcast" => Broadcast(shape.ok_or_else(|| missing("shape"))?.into()),
            "cast" => Cast(dtype_from_name(dtype.ok_or_else(|| missing("dtype"))?)?),
            _ => Primitive::from_name(name)
                .ok_or_else(|| PyValueError::new_err(format!("unknown primitive {name:?}")))?,
        };
        // Validate captures and literals before the Python handle can retain
        // an invalid or graph-bearing constant beyond its trace.
        if inner.arity() == 0 {
            inner.infer(&[]).map_err(invalid)?;
        }
        Ok(Self { inner })
    }

    #[getter]
    fn branches(&self) -> Vec<super::super::PyProgram> {
        use super::super::{PyProgram, Tree};
        match &self.inner {
            Primitive::Branch(region) => region
                .branches()
                .iter()
                .map(|p| PyProgram {
                    inner: p.clone(),
                    input: Tree::Tuple(p.inputs().iter().map(|_| Tree::Tensor).collect()),
                    output: Tree::Tensor,
                })
                .collect(),
            _ => vec![],
        }
    }
    #[getter]
    fn order(&self) -> Option<u32> {
        match self.inner {
            Primitive::Special(rivet_core::Special::Polygamma(n)) => Some(n),
            Primitive::Special(
                rivet_core::Special::BesselJn(n) | rivet_core::Special::BesselYn(n),
            ) => Some(u32::from(n)),
            _ => None,
        }
    }

    #[getter]
    fn beta_shape(&self) -> Option<(f64, f64)> {
        match self.inner {
            Primitive::Special(
                rivet_core::Special::Betainc(shape) | rivet_core::Special::BetaDensity(shape),
            ) => Some(shape.parameters()),
            _ => None,
        }
    }
    #[getter]
    fn zeta_exponent(&self) -> Option<f64> {
        match self.inner {
            Primitive::Special(rivet_core::Special::Zeta(s)) => Some(s.value()),
            _ => None,
        }
    }

    #[getter]
    fn random_key(&self) -> Option<PyRandomKey> {
        if let Primitive::Random(draw) = &self.inner {
            Some(PyRandomKey(draw.key()))
        } else {
            None
        }
    }
    #[getter]
    fn random_batch_rank(&self) -> Option<usize> {
        if let Primitive::Random(draw) = &self.inner {
            Some(draw.batch_rank())
        } else {
            None
        }
    }
    #[getter]
    fn target_device(&self) -> Option<String> {
        match &self.inner {
            Primitive::DeviceCopy(d) => Some(d.to_string()),
            _ => None,
        }
    }
    #[getter]
    fn matrix_function(&self) -> Option<&'static str> {
        match &self.inner {
            Primitive::Factor(f) | Primitive::FactorJvp(f) | Primitive::FactorVjp(f) => {
                Some(f.name())
            }
            _ => None,
        }
    }
    #[getter]
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    #[getter]
    fn arity(&self) -> usize {
        self.inner.arity()
    }

    #[pyo3(signature=(*inputs))]
    fn infer(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<PyTensorSpec> {
        let args = operands(inputs)?;
        let specs = args
            .iter()
            .map(|x| Ok(&x.cast::<PyTensorSpec>()?.get().inner))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTensorSpec {
            inner: self.inner.infer(&specs).map_err(invalid)?,
        })
    }

    #[pyo3(signature=(*inputs))]
    fn execute(&self, py: Python<'_>, inputs: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        let args = operands(inputs)?;
        let tensors = args
            .iter()
            .map(|x| Ok(&x.cast::<PyTensor>()?.get().inner))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| self.inner.execute(&tensors))
            .map(PyTensor::from)
            .map_err(invalid)
    }

    fn __repr__(&self) -> String {
        format!("Primitive(name='{}', arity={})", self.name(), self.arity())
    }
}
