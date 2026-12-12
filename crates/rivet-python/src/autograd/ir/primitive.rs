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
        let random = matches!(name, "random_uniform" | "random_normal");
        let indexed_add = matches!(name, "index_add" | "scatter_add");
        let indexed = indexed_add || matches!(name, "index_select" | "gather");
        if value.is_some() && !matches!(name, "constant" | "scalar")
            || dtype.is_some() && !matches!(name, "scalar" | "cast") && !random
            || order.is_some() && !matches!(name, "polygamma" | "bessel_jn" | "bessel_yn")
            || (a.is_some() || b.is_some()) && !matches!(name, "betainc" | "beta_density")
            || s.is_some() && name != "zeta"
            || key.is_some() && !random
            || exponent.is_some() && name != "powf"
            || axes.is_some() && !matches!(name, "sum" | "mean" | "permute")
            || keepdim.is_some() && !matches!(name, "sum" | "mean")
            || shape.is_some() && !indexed && !random && !matches!(name, "reshape" | "broadcast")
            || (indexes.is_some() || dim.is_some()) && !indexed
            || zero_base.is_some() && !indexed_add
        {
            return Err(PyValueError::new_err(format!(
                "unexpected options for primitive {name:?}"
            )));
        }
        let inner = match name {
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
            "lt" => Less,
            "add" => Add,
            "sub" => Sub,
            "mul" => Mul,
            "div" => Div,
            "pow" => Pow,
            "atan2" => Atan2,
            "hypot" => Hypot,
            "matmul" => Matmul,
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
            "neg" => Neg,
            "sin" => Sin,
            "cos" => Cos,
            "exp" => Exp,
            "log" => Log,
            "tanh" => Tanh,
            "sqrt" => Sqrt,
            "sigmoid" => Sigmoid,
            "positive_lgamma" => Special(rivet_core::Special::PositiveLgamma),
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
            "erf" => Special(rivet_core::Special::Erf),
            "erfc" => Special(rivet_core::Special::Erfc),
            "erfinv" => Special(rivet_core::Special::Erfinv),
            "gamma" => Special(rivet_core::Special::Gamma),
            "lgamma" => Special(rivet_core::Special::Lgamma),
            "digamma" => Special(rivet_core::Special::Digamma),
            "polygamma" => Special(rivet_core::Special::Polygamma(
                order.ok_or_else(|| missing("order"))?,
            )),
            "log_ndtr" => Special(rivet_core::Special::LogNdtr),
            "log_ndtr_slope" => Special(rivet_core::Special::LogNdtrSlope),
            "log_ndtr_remainder" => Special(rivet_core::Special::LogNdtrRemainder),
            "powf" => Powf(exponent.ok_or_else(|| missing("exponent"))?),
            "sum" => Sum(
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
            "stop_gradient" => StopGradient,
            _ => return Err(PyValueError::new_err(format!("unknown primitive {name:?}"))),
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
