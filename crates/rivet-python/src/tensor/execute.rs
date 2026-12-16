use super::*;
use pyo3::IntoPyObjectExt;
use rivet_core::{OpParams, OpResult, OpScalar};

fn parameters(op: OpId, dtype: Option<DType>, kwargs: &Bound<'_, PyDict>) -> PyResult<OpParams> {
    let def = op.definition();
    let fields = def.schema.parameters;
    for key in kwargs.keys() {
        let name = key.extract::<String>()?;
        if !fields.contains(&name.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unexpected parameter {name} for {op}"
            )));
        }
    }
    let required = |name: &str| {
        kwargs
            .get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("missing parameter {name} for {op}")))
    };
    macro_rules! arg {
        ($name:expr) => {
            required($name)?.extract()?
        };
        ($name:expr,$default:expr) => {
            kwargs
                .get_item($name)?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or($default)
        };
    }
    let scalar = |name: &str| -> PyResult<OpScalar> {
        let value = required(name)?;
        let dtype = dtype.ok_or_else(|| PyValueError::new_err("expected a tensor operand"))?;
        with_scalar!(dtype, &value, |v| OpScalar::new(v)).map_err(input_error)
    };
    Ok(match fields {
        ["value" | "rhs" | "scalar"] => OpParams::Scalar(scalar(fields[0])?),
        ["min", "max"] => OpParams::Clamp {
            min: scalar("min")?,
            max: scalar("max")?,
        },
        ["mul", "add"] => OpParams::Affine {
            mul: arg!("mul"),
            add: arg!("add"),
        },
        ["exponent"] => OpParams::Exponent(arg!("exponent")),
        ["alpha"] => OpParams::Alpha(arg!("alpha")),
        ["negative_slope"] => OpParams::NegativeSlope(arg!("negative_slope")),
        ["decimals"] => OpParams::Decimals(arg!("decimals")),
        [] => OpParams::None,
        ["dim"] => OpParams::Dim(arg!("dim")),
        ["dims"] => OpParams::Dims(arg!("dims")),
        ["axis"] => match kwargs
            .get_item("axis")?
            .map(|v| v.extract::<Option<isize>>())
            .transpose()?
            .flatten()
        {
            Some(d) => OpParams::Dim(d),
            None => OpParams::None,
        },
        ["dim1", "dim2"] | ["a", "b"] | ["start_dim", "end_dim"] => {
            OpParams::Dims(vec![arg!(fields[0]), arg!(fields[1])])
        }
        ["shape"] => OpParams::Shape(arg!("shape")),
        ["dtype"] => OpParams::DType(dtype_from_name(arg!("dtype"))?),
        ["shape", "dtype", "device"] => OpParams::Factory {
            shape: required("shape")?.extract::<Vec<usize>>()?.into(),
            dtype: dtype_from_name(arg!("dtype"))?,
            device: if let Some(d) = kwargs.get_item("device")? {
                device_from_name(d.extract()?)?
            } else {
                Device::Cpu
            },
        },
        ["dim", "keepdim"] => OpParams::DimKeep {
            dim: arg!("dim"),
            keepdim: arg!("keepdim", false),
        },
        ["dims", "keepdim"] => OpParams::DimsKeep {
            dims: arg!("dims"),
            keepdim: arg!("keepdim", false),
        },
        ["dims", "keepdim", "correction"] => OpParams::Stats {
            dims: arg!("dims"),
            keepdim: arg!("keepdim", false),
            correction: arg!("correction", 1),
        },
        ["dim", "correction"] => OpParams::Correction {
            dim: arg!("dim"),
            correction: arg!("correction", 1),
        },
        ["dim", "descending"] => OpParams::Sort {
            dim: arg!("dim", -1),
            descending: arg!("descending", false),
        },
        ["k", "dim", "largest", "sorted"] => OpParams::TopK {
            k: arg!("k"),
            dim: arg!("dim", -1),
            largest: arg!("largest", true),
            sorted: arg!("sorted", true),
        },
        ["size", "dim"] | ["chunks", "dim"] => OpParams::Split {
            dim: arg!("dim", 0),
            size: arg!(fields[0]),
        },
        ["dim", "times"] => OpParams::Split {
            dim: arg!("dim"),
            size: arg!("times"),
        },
        ["dim", "n", "norm"] => OpParams::Fft {
            dim: arg!("dim", -1),
            n: arg!("n", None),
            norm: if let Some(n) = kwargs.get_item("norm")? {
                spectral::parse_norm(n.extract()?)?
            } else {
                rivet_core::FftNorm::Backward
            },
        },
        ["indices"] => OpParams::Slice(
            required("indices")?
                .try_iter()?
                .map(|v| parse_index(&v?))
                .collect::<PyResult<_>>()?,
        ),
        ["equation"] => OpParams::Equation(arg!("equation")),
        ["transpose"] => OpParams::Transpose(arg!("transpose", false)),
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported apply signature for {op}"
            )));
        }
    })
}

#[pymethods]
impl PyTensor {
    /// Registered operations that accept the shared Tensor.apply calling convention.
    #[staticmethod]
    fn apply_ops() -> Vec<&'static str> {
        Tensor::apply_ops().map(OpId::name).collect()
    }

    /// Apply an operation using the parameter names from op_schema.
    #[staticmethod]
    #[pyo3(signature=(op, inputs, **kwargs))]
    fn apply(
        py: Python<'_>,
        op: &str,
        inputs: Vec<PyRef<'_, Self>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let id = op.parse::<OpId>().map_err(input_error)?;
        if !id.definition().can_apply() {
            return Err(PyValueError::new_err(format!(
                "{op} has no apply signature"
            )));
        }
        let dtype = inputs.first().map(|x| x.inner.dtype());
        let params = match kwargs {
            None if id.definition().schema.parameters.is_empty() => OpParams::None,
            Some(args) => parameters(id, dtype, args)?,
            None => parameters(id, dtype, &PyDict::new(py))?,
        };
        let xs: Vec<_> = inputs.iter().map(|t| &t.inner).collect();
        let output = py
            .detach(|| Tensor::apply(id, &xs, &params))
            .map_err(input_error)?;
        match output {
            OpResult::Tensor(t) => Self::from(t).into_py_any(py),
            OpResult::Pair(a, b) => (Self::from(a), Self::from(b)).into_py_any(py),
            OpResult::Triple(a, b, c) => {
                (Self::from(a), Self::from(b), Self::from(c)).into_py_any(py)
            }
            OpResult::List(ts) => ts
                .into_iter()
                .map(Self::from)
                .collect::<Vec<_>>()
                .into_py_any(py),
            OpResult::Bool(b) => b.into_py_any(py),
            OpResult::Index(i) => i.into_py_any(py),
            _ => Err(PyValueError::new_err("unsupported apply output")),
        }
    }
}
