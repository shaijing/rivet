use super::*;
use pyo3::IntoPyObjectExt;
use rivet_core::{OpParams, OpResult, OpScalar};

pub(super) fn parameters(
    op: OpId,
    dtype: Option<DType>,
    kwargs: &Bound<'_, PyDict>,
    arrays: &mut Vec<Tensor>,
) -> PyResult<OpParams> {
    let def = op.primitive();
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
    let device = || -> PyResult<Device> {
        if let Some(d) = kwargs.get_item("device")? {
            device_from_name(d.extract()?)
        } else {
            Ok(Device::Cpu)
        }
    };
    let requested_dtype = |default: DType| -> PyResult<DType> {
        if let Some(v) = kwargs.get_item("dtype")? {
            dtype_from_name(v.extract()?)
        } else {
            Ok(default)
        }
    };
    let dtype = if matches!(
        op,
        OpId::Full | OpId::Arange | OpId::ArangeStep | OpId::Linspace
    ) {
        let mut default = DType::I64;
        for &name in fields {
            if matches!(name, "value" | "start" | "end" | "step")
                && !required(name)?.hasattr("__index__")?
            {
                default = DType::F32;
            }
        }
        Some(requested_dtype(if op == OpId::Linspace {
            DType::F32
        } else {
            default
        })?)
    } else {
        dtype
    };
    let scalar = |name: &str| -> PyResult<OpScalar> {
        let value = required(name)?;
        let dtype = dtype.ok_or_else(|| PyValueError::new_err("expected a tensor operand"))?;
        with_scalar!(dtype, &value, |v| OpScalar::new(v)).map_err(input_error)
    };
    let fill = || -> PyResult<OpScalar> {
        let zero = 0i64.into_pyobject(kwargs.py())?.into_any();
        let value = kwargs
            .get_item("fill")?
            .filter(|v| !v.is_none())
            .unwrap_or(zero);
        let dtype = dtype.ok_or_else(|| PyValueError::new_err("expected a tensor operand"))?;
        with_scalar!(dtype, &value, |v| OpScalar::new(v)).map_err(input_error)
    };
    let padding_side = || sequence::side(&arg!("side", String::from("right")));
    let indices = || {
        required("indices")?
            .try_iter()?
            .map(|v| parse_index(&v?))
            .collect::<PyResult<Vec<_>>>()
    };
    Ok(match fields {
        ["num_classes"] => OpParams::Count(arg!("num_classes")),
        ["num_classes", "dim", "dtype", "ignore_index"] => OpParams::OneHotAs {
            num_classes: arg!("num_classes"),
            dim: arg!("dim", -1),
            dtype: requested_dtype(DType::F32)?,
            ignore_index: arg!("ignore_index", None),
        },
        [
            "num_classes",
            "dim",
            "on_value",
            "off_value",
            "dtype",
            "ignore_index",
        ] => {
            let dtype = requested_dtype(DType::F32)?;
            let value = |name| -> PyResult<OpScalar> {
                let v = required(name)?;
                with_scalar!(dtype, &v, |x| OpScalar::new(x)).map_err(input_error)
            };
            OpParams::OneHotFill {
                num_classes: arg!("num_classes"),
                dim: arg!("dim", -1),
                on_value: value("on_value")?,
                off_value: value("off_value")?,
                ignore_index: arg!("ignore_index", None),
            }
        }
        ["nan", "posinf", "neginf"] => OpParams::NanToNum {
            nan: arg!("nan", 0.),
            posinf: arg!("posinf", None),
            neginf: arg!("neginf", None),
        },
        ["rtol", "atol", "equal_nan"] => OpParams::Close {
            rtol: arg!("rtol", 1e-5),
            atol: arg!("atol", 1e-8),
            equal_nan: arg!("equal_nan", false),
        },
        ["padding", "mode"] => OpParams::Pad {
            padding: arg!("padding"),
            mode: match arg!("mode", String::from("zero")).as_str() {
                "zero" | "constant" => PadMode::Zero,
                "reflect" => PadMode::Reflect,
                "edge" => PadMode::Edge,
                _ => return Err(PyValueError::new_err("invalid padding mode")),
            },
        },
        ["padding", "value"] => OpParams::PadConstant {
            padding: arg!("padding"),
            value: scalar("value")?,
        },
        ["dim", "left", "right"] => OpParams::PadAxis {
            dim: arg!("dim"),
            left: arg!("left"),
            right: arg!("right"),
        },
        ["sample_shape", "fill"] => OpParams::StackPadded {
            sample_shape: arg!("sample_shape"),
            fill: fill()?,
        },
        ["dim", "start"] => OpParams::SliceScatter {
            dim: arg!("dim"),
            start: arg!("start"),
        },
        ["indices", "value"] => OpParams::SliceFill {
            indices: indices()?,
            value: scalar("value")?,
        },
        ["add"] => OpParams::ScatterNd {
            add: arg!("add", false),
        },
        ["q", "dim", "keepdim"] => OpParams::Quantile {
            q: arg!("q"),
            dim: arg!("dim", -1),
            keepdim: arg!("keepdim", false),
        },
        ["p", "dim", "keepdim"] => OpParams::Percentile {
            p: arg!("p"),
            dim: arg!("dim", -1),
            keepdim: arg!("keepdim", false),
        },
        ["descending"] => OpParams::Descending(arg!("descending", false)),
        ["fill", "side"] => OpParams::PadSequence {
            fill: fill()?,
            side: padding_side()?,
        },
        ["max_len", "side"] => OpParams::LengthsToMask {
            max_len: arg!("max_len", None),
            side: padding_side()?,
        },
        ["dims", "keepdim"] if matches!(op, OpId::MaskedSum | OpId::MaskedMean) => {
            OpParams::MaskedReduction {
                dims: arg!("dims", None),
                keepdim: arg!("keepdim", false),
            }
        }
        ["bins", "range"] => OpParams::Histogram {
            bins: arg!("bins", 10),
            range: arg!("range", None),
        },
        ["minlength", "max_bins"] => OpParams::BinCount {
            minlength: arg!("minlength", 0),
            max_bins: arg!("max_bins", 16_777_216),
        },
        ["samples", "replacement", "rng"] => OpParams::Multinomial {
            samples: arg!("samples"),
            replacement: arg!("replacement", false),
        },
        ["diagonal"] => OpParams::Offset(arg!("diagonal", 0)),
        ["dim", "p", "keepdim"] => OpParams::VectorNorm {
            dim: arg!("dim", -1),
            p: arg!("p", 2.),
            keepdim: arg!("keepdim", false),
        },
        ["dim", "p", "eps"] => OpParams::Normalize {
            dim: arg!("dim", -1),
            p: arg!("p", 2.),
            eps: arg!("eps", 1e-12),
        },
        ["dim", "eps"] => OpParams::CosineSimilarity {
            dim: arg!("dim", -1),
            eps: arg!("eps", 1e-8),
        },
        ["left", "right"] => OpParams::Tensordot {
            left: arg!("left"),
            right: arg!("right"),
        },
        ["normalized_shape", "eps"] => OpParams::FeatureNorm {
            normalized_shape: arg!("normalized_shape"),
            eps: arg!("eps", 1e-5),
        },
        ["axis"] if op == OpId::Quantize => OpParams::Quantize {
            axis: arg!("axis", None),
        },
        ["axis", "dtype"] => OpParams::Dequantize {
            axis: arg!("axis", None),
            dtype: requested_dtype(DType::F32)?,
        },
        ["device"] => OpParams::Device(device()?),

        ["sizes", "dim"] => OpParams::SplitSizes {
            sizes: arg!("sizes"),
            dim: arg!("dim", 0),
        },
        ["source", "destination"] if op == OpId::MoveDim => OpParams::MoveDim {
            source: arg!("source"),
            destination: arg!("destination"),
        },
        ["source", "destination"] => OpParams::MoveDims {
            source: arg!("source"),
            destination: arg!("destination"),
        },
        ["repeats", "dim"] => OpParams::Split {
            size: arg!("repeats"),
            dim: arg!("dim"),
        },
        ["shift", "dim"] => OpParams::Roll {
            shift: arg!("shift"),
            dim: arg!("dim"),
        },
        ["shifts", "dims"] => OpParams::RollDims {
            shifts: arg!("shifts"),
            dims: arg!("dims"),
        },
        ["repeats"] => OpParams::Repeats(arg!("repeats")),
        ["dim", "start", "len"] => OpParams::Narrow {
            dim: arg!("dim"),
            start: arg!("start"),
            len: arg!("len"),
        },
        ["dim", "size", "step"] => OpParams::Unfold {
            dim: arg!("dim"),
            size: arg!("size"),
            step: arg!("step"),
        },
        ["index"] | ["start"] => OpParams::Index(arg!(fields[0])),
        ["dim", "index"] => OpParams::GetOnDim {
            dim: arg!("dim"),
            index: arg!("index"),
        },
        ["left_shape"] => OpParams::Shape(arg!("left_shape")),
        ["start_dim"] | ["end_dim"] => OpParams::Dim(arg!(fields[0])),
        ["count"] => OpParams::Count(arg!("count")),
        ["offset"] => OpParams::Offset(arg!("offset", 0)),
        ["offset", "dim1", "dim2"] => OpParams::Diagonal {
            offset: arg!("offset", 0),
            dim1: arg!("dim1", 0),
            dim2: arg!("dim2", 1),
        },
        ["indexing"] => {
            OpParams::GridIndexing(factories::indexing(&arg!("indexing", String::from("ij")))?)
        }
        ["exponent"] if op == OpId::PowiScalar => OpParams::Power(arg!("exponent")),
        ["value", "shape", "dtype", "device"] => OpParams::Full {
            value: scalar("value")?,
            shape: required("shape")?.extract::<Vec<usize>>()?.into(),
            device: device()?,
        },
        ["start", "end", "dtype", "device"] | ["start", "end", "step", "dtype", "device"] => {
            OpParams::Arange {
                start: scalar("start")?,
                end: scalar("end")?,
                step: if op == OpId::ArangeStep {
                    Some(scalar("step")?)
                } else {
                    None
                },
                device: device()?,
            }
        }
        ["start", "end", "steps", "endpoint", "dtype", "device"] => OpParams::Linspace {
            start: scalar("start")?,
            end: scalar("end")?,
            steps: arg!("steps"),
            endpoint: arg!("endpoint", true),
            device: device()?,
        },
        [
            "start",
            "end",
            "steps",
            "base",
            "endpoint",
            "dtype",
            "device",
        ] => OpParams::Logspace {
            start: arg!("start"),
            end: arg!("end"),
            steps: arg!("steps"),
            base: arg!("base", 10.),
            endpoint: arg!("endpoint", true),
            dtype: requested_dtype(DType::F32)?,
            device: device()?,
        },
        ["rows", "cols", "diagonal", "dtype", "device"] => {
            let rows = arg!("rows");
            OpParams::Eye {
                rows,
                cols: arg!("cols", rows),
                diagonal: arg!("diagonal", 0),
                dtype: requested_dtype(DType::F32)?,
                device: device()?,
            }
        }
        ["shape", "diagonal", "device"] => OpParams::TriangleMask {
            shape: required("shape")?.extract::<Vec<usize>>()?.into(),
            diagonal: arg!("diagonal", 0),
            device: device()?,
        },
        ["rng"] => OpParams::None,
        ["n", "device", "rng"] => OpParams::RandPerm {
            n: arg!("n"),
            device: device()?,
        },
        ["low", "high", "shape", "dtype", "device", "rng"] => OpParams::RandInt {
            low: arg!("low"),
            high: arg!("high"),
            shape: required("shape")?.extract::<Vec<usize>>()?.into(),
            dtype: requested_dtype(DType::I64)?,
            device: device()?,
        },
        ["shape", "dtype", "device", "rng"] => OpParams::Factory {
            shape: required("shape")?.extract::<Vec<usize>>()?.into(),
            dtype: requested_dtype(DType::F32)?,
            device: device()?,
        },
        ["c", "s"] => OpParams::Rotation {
            c: arg!("c"),
            s: arg!("s"),
        },
        ["value" | "rhs" | "scalar" | "lhs"] => OpParams::Scalar(scalar(fields[0])?),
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
        ["indices"] if op == OpId::AdvancedIndex => {
            let mut indices = Vec::new();
            let mut array_positions = Vec::new();
            for (i, key) in required("indices")?.try_iter()?.enumerate() {
                let key = key?;
                if let Ok(x) = key.extract::<PyRef<'_, PyTensor>>() {
                    array_positions.push(i);
                    arrays.push(x.inner.clone())
                } else {
                    indices.push(parse_index(&key)?)
                }
            }
            OpParams::Advanced {
                indices,
                array_positions,
            }
        }
        ["indices"] => OpParams::Slice(indices()?),
        ["equation"] => OpParams::Equation(arg!("equation")),
        ["alpha", "beta"] => OpParams::Coefficients {
            alpha: arg!("alpha", 1.),
            beta: arg!("beta", 1.),
        },
        ["alpha", "beta", "transpose"] => OpParams::BatchAddmv {
            alpha: arg!("alpha", 1.),
            beta: arg!("beta", 1.),
            transpose: arg!("transpose", false),
        },
        ["upper"] => OpParams::Upper {
            upper: arg!("upper", false),
        },
        ["upper", "unit_diagonal"] => OpParams::Triangle {
            upper: arg!("upper", false),
            unit_diagonal: arg!("unit_diagonal", false),
        },
        ["alpha", "beta", "upper"] => OpParams::RankUpdate {
            alpha: arg!("alpha", 1.),
            beta: arg!("beta", 1.),
            upper: arg!("upper", false),
        },
        ["transpose", "alpha", "beta", "upper"] => OpParams::GramUpdate {
            transpose: arg!("transpose", false),
            alpha: arg!("alpha", 1.),
            beta: arg!("beta", 1.),
            upper: arg!("upper", false),
        },
        ["upper", "side"] => OpParams::Symmetric {
            upper: arg!("upper", false),
            side: side(&arg!("side", String::from("left")))?,
        },
        ["transpose", "alpha"] => OpParams::MatrixCopy {
            transpose: arg!("transpose", false),
            alpha: arg!("alpha", 1.),
        },
        ["dim", "output_size", "step"] => OpParams::Fold {
            dim: arg!("dim"),
            output_size: arg!("output_size"),
            step: arg!("step"),
        },
        ["size", "layout"] | ["size", "align_corners", "layout"] => structured(op, kwargs)?,
        _ if fields.contains(&"options") => structured(op, kwargs)?,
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
        Self::bind(py, op.parse().map_err(input_error)?, inputs, kwargs)
    }
}

impl PyTensor {
    pub(super) fn bind(
        py: Python<'_>,
        id: OpId,
        inputs: Vec<PyRef<'_, Self>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        if !id.primitive().can_apply() {
            return Err(PyValueError::new_err(format!(
                "{id} has no apply signature"
            )));
        }
        let dtype = inputs.first().map(|x| x.inner.dtype());
        let mut arrays = Vec::new();
        let params = match kwargs {
            None if id.primitive().schema.parameters.is_empty() => OpParams::None,
            Some(args) => parameters(id, dtype, args, &mut arrays)?,
            None => parameters(id, dtype, &PyDict::new(py), &mut arrays)?,
        };
        let xs: Vec<_> = inputs
            .iter()
            .map(|t| &t.inner)
            .chain(arrays.iter())
            .collect();
        let generator = kwargs.map(|k| k.get_item("rng")).transpose()?.flatten();
        let output = if let Some(g) = generator.filter(|g| !g.is_none()) {
            let g = g.cast::<crate::random::PyGenerator>()?.get();
            py.detach(|| {
                let mut stream = g.lock()?;
                id.primitive()
                    .bind_with_rng(&xs, &params, &mut stream)
                    .map_err(input_error)
            })?
        } else {
            py.detach(|| id.primitive().bind(&xs, &params))
                .map_err(input_error)?
        };
        match output {
            OpResult::Iterator(iter) => advanced::PyDimIter { iter }.into_py_any(py),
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

fn side(name: &str) -> PyResult<rivet_core::MatrixSide> {
    match name {
        "left" => Ok(rivet_core::MatrixSide::Left),
        "right" => Ok(rivet_core::MatrixSide::Right),
        _ => Err(PyValueError::new_err("expected left or right")),
    }
}

fn structured(op: OpId, kwargs: &Bound<'_, PyDict>) -> PyResult<OpParams> {
    use rivet_core::{
        ConvOptions, GridPadding, GridSampleOptions, Pool2dOptions, ResizeOptions, StftOptions,
        TriangularOptions,
    };
    use spatial::{Pair, parse_layout, parse_mode};
    let options = match kwargs.get_item("options")? {
        Some(o) => o.cast_into::<PyDict>()?,
        None => PyDict::new(kwargs.py()),
    };
    let allowed: &[&str] = match op {
        OpId::Stft => &["n_fft", "hop_length", "center", "onesided", "norm"],
        OpId::AvgPool2d | OpId::MaxPool2d => &["kernel_size", "stride", "padding", "layout"],
        OpId::Interpolate1d | OpId::Interpolate2d => {
            &["mode", "align_corners", "antialias", "layout"]
        }
        OpId::GridSample2d => &["mode", "padding_mode", "align_corners", "layout"],
        OpId::Conv1d | OpId::Conv2d => &["stride", "padding", "dilation", "groups", "layout"],
        OpId::ConvTranspose1d | OpId::ConvTranspose2d => &[
            "stride",
            "padding",
            "dilation",
            "groups",
            "layout",
            "output_padding",
        ],
        OpId::Fold2d => &["stride", "padding", "dilation", "layout"],
        _ => &["upper", "unit_diagonal", "transpose", "side"],
    };
    for k in options.keys() {
        let name = k.extract::<String>()?;
        if !allowed.contains(&name.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown option {name} for {op}"
            )));
        }
    }
    macro_rules! read {
        ($d:expr,$k:literal) => {
            $d.get_item($k)?
                .ok_or_else(|| PyValueError::new_err(concat!("missing ", $k)))?
                .extract()?
        };
        ($d:expr,$k:literal,$v:expr) => {
            $d.get_item($k)?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or($v)
        };
    }
    macro_rules! opt{($($t:tt)*)=>{read!(options,$($t)*)}}
    let string = |k: &str, default: &str| -> PyResult<String> {
        Ok(options
            .get_item(k)?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or_else(|| default.to_owned()))
    };
    let pair = |d: &Bound<'_, PyDict>, k: &str| -> PyResult<[usize; 2]> {
        Ok(d.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("missing {k}")))?
            .extract::<Pair>()?
            .values())
    };
    let signal = matches!(
        op,
        OpId::Conv1d | OpId::ConvTranspose1d | OpId::Interpolate1d | OpId::UpsampleNearest1d
    );
    let layout = parse_layout(
        &kwargs
            .get_item("layout")?
            .map(|v| v.extract::<String>())
            .transpose()?
            .unwrap_or(string("layout", "channels_first")?),
        signal,
    )?;
    Ok(match op {
        OpId::Stft => {
            let mut o = StftOptions::new(opt!("n_fft"));
            o.hop_length = opt!("hop_length", None::<usize>).unwrap_or(o.hop_length);
            o.center = opt!("center", o.center);
            o.onesided = opt!("onesided", o.onesided);
            o.norm = spectral::parse_norm(&string("norm", "backward")?)?;
            OpParams::Stft { options: o }
        }
        OpId::MaxPool2d | OpId::AvgPool2d => {
            let kernel_size = pair(&options, "kernel_size")?;
            let options = Pool2dOptions {
                kernel_size,
                stride: opt!("stride", None::<Pair>)
                    .map(Pair::values)
                    .unwrap_or(kernel_size),
                padding: opt!("padding", Pair::One(0)).values(),
                layout,
            };
            if op == OpId::AvgPool2d {
                OpParams::AvgPool {
                    options,
                    count_include_pad: read!(kwargs, "count_include_pad", true),
                }
            } else {
                OpParams::MaxPool { options }
            }
        }
        OpId::AdaptiveAvgPool2d | OpId::AdaptiveMaxPool2d | OpId::UpsampleNearest2d => {
            OpParams::Size2d {
                size: pair(kwargs, "size")?,
                layout,
            }
        }
        OpId::UpsampleNearest1d => OpParams::Size1d {
            size: read!(kwargs, "size"),
            layout,
        },
        OpId::UpsampleBilinear2d => OpParams::Bilinear {
            size: pair(kwargs, "size")?,
            align_corners: read!(kwargs, "align_corners", false),
            layout,
        },
        OpId::Interpolate1d | OpId::Interpolate2d => {
            let options = ResizeOptions {
                mode: parse_mode(&string("mode", "nearest")?, signal)?,
                align_corners: opt!("align_corners", false),
                antialias: opt!("antialias", false),
                layout,
            };
            if signal {
                OpParams::Resize1d {
                    size: read!(kwargs, "size"),
                    options,
                }
            } else {
                OpParams::Resize2d {
                    size: pair(kwargs, "size")?,
                    options,
                }
            }
        }
        OpId::GridSample2d => OpParams::Grid {
            options: GridSampleOptions {
                mode: parse_mode(&string("mode", "bilinear")?, false)?,
                align_corners: opt!("align_corners", false),
                layout,
                padding: match string("padding_mode", "zeros")?.as_str() {
                    "zeros" => GridPadding::Zeros,
                    "reflection" => GridPadding::Reflection,
                    "border" => GridPadding::Border,
                    _ => return Err(PyValueError::new_err("invalid padding mode")),
                },
            },
        },
        OpId::Conv1d | OpId::ConvTranspose1d => OpParams::Conv1d {
            options: ConvOptions {
                stride: [opt!("stride", 1)],
                padding: [opt!("padding", 0)],
                dilation: [opt!("dilation", 1)],
                output_padding: [opt!("output_padding", 0)],
                groups: opt!("groups", 1),
                layout,
            },
        },
        OpId::Conv2d | OpId::ConvTranspose2d | OpId::Fold2d => {
            let options = ConvOptions {
                stride: opt!("stride", Pair::One(1)).values(),
                padding: opt!("padding", Pair::One(0)).values(),
                dilation: opt!("dilation", Pair::One(1)).values(),
                output_padding: opt!("output_padding", Pair::One(0)).values(),
                groups: opt!("groups", 1),
                layout,
            };
            if op == OpId::Fold2d {
                OpParams::Fold2d {
                    options,
                    output_size: pair(kwargs, "output_size")?,
                    kernel_size: pair(kwargs, "kernel_size")?,
                }
            } else {
                OpParams::Conv2d { options }
            }
        }
        _ => OpParams::Triangular {
            options: TriangularOptions {
                upper: opt!("upper", false),
                unit_diagonal: opt!("unit_diagonal", false),
                transpose: opt!("transpose", false),
                side: side(&string("side", "left")?)?,
            },
        },
    })
}

/// A private contiguous copy for exclusive updates. into_tensor consumes it.
#[pyclass(name = "ExclusiveTensor", module = "rivet")]
pub(crate) struct PyExclusiveTensor(Option<rivet_core::ExclusiveTensor>);

fn consumed() -> PyErr {
    PyValueError::new_err("exclusive tensor was already consumed")
}

impl PyExclusiveTensor {
    fn inner(&self) -> PyResult<&rivet_core::ExclusiveTensor> {
        self.0.as_ref().ok_or_else(consumed)
    }
}

#[pymethods]
impl PyExclusiveTensor {
    fn spec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        super::inference::spec_dict(py, self.inner()?.spec())
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner()?.dims().iter().copied())
    }

    #[getter]
    fn dtype(&self) -> PyResult<&'static str> {
        Ok(self.inner()?.dtype().name())
    }

    #[getter]
    fn device(&self) -> PyResult<String> {
        Ok(device_name(self.inner()?.device()))
    }

    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner()?.stride().iter().copied())
    }

    #[getter]
    fn storage_offset(&self) -> PyResult<usize> {
        Ok(self.inner()?.layout().start_offset())
    }

    fn storage_bounds(&self) -> PyResult<Option<(usize, usize)>> {
        Ok(self.inner()?.layout().storage_bounds())
    }

    fn is_contiguous(&self) -> PyResult<bool> {
        Ok(self.inner()?.layout().is_contiguous())
    }

    fn validate_for_storage(&self, storage_len: usize) -> PyResult<()> {
        self.inner()?
            .layout()
            .validate_for_storage(storage_len)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[new]
    fn new(py: Python<'_>, source: &PyTensor) -> PyResult<Self> {
        py.detach(|| rivet_core::ExclusiveTensor::copy_from_tensor(&source.inner))
            .map(|x| Self(Some(x)))
            .map_err(input_error)
    }
    #[staticmethod]
    fn apply_ops() -> Vec<&'static str> {
        rivet_core::ExclusiveTensor::apply_ops()
            .map(OpId::name)
            .collect()
    }
    /// Mutate this destination using positional read inputs, a sequence of
    /// read inputs, or one exclusive peer for swap and rotate.
    #[pyo3(signature=(op, other=None, *others, **kwargs))]
    fn apply(
        &mut self,
        py: Python<'_>,
        op: &str,
        other: Option<&Bound<'_, PyAny>>,
        others: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        self.bind(py, op.parse().map_err(input_error)?, other, others, kwargs)
    }
    fn into_tensor(&mut self) -> PyResult<PyTensor> {
        Ok(self.0.take().ok_or_else(consumed)?.into_tensor().into())
    }
}

impl PyExclusiveTensor {
    pub(super) fn bind(
        &mut self,
        py: Python<'_>,
        id: OpId,
        other: Option<&Bound<'_, PyAny>>,
        others: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        use rivet_core::ExclusiveOperand;
        if !id.primitive().can_apply_exclusive() {
            return Err(PyValueError::new_err("expected an in-place operation"));
        }
        let empty = PyDict::new(py);
        let params = parameters(id, None, kwargs.unwrap_or(&empty), &mut Vec::new())?;
        let dest = self.0.as_mut().ok_or_else(consumed)?;
        let mut apply = |operand| {
            id.primitive()
                .bind_exclusive(dest, operand, &params)
                .map_err(input_error)
        };
        if let Some(y) = other.filter(|x| x.is_instance_of::<Self>()) {
            if !others.is_empty() {
                return Err(PyValueError::new_err("expected one writable peer"));
            }
            let mut peer = y.extract::<PyRefMut<'_, Self>>()?;
            let peer = peer.0.as_mut().ok_or_else(consumed)?;
            return py.detach(|| apply(ExclusiveOperand::Write(peer)));
        }
        let inputs = match other {
            Some(x) if x.is_instance_of::<PyTensor>() => {
                let mut inputs = vec![x.extract::<PyRef<'_, PyTensor>>()?];
                for arg in others.iter() {
                    inputs.push(arg.extract()?);
                }
                inputs
            }
            Some(xs) if others.is_empty() => xs.extract::<Vec<PyRef<'_, PyTensor>>>()?,
            None if others.is_empty() => Vec::new(),
            _ => return Err(PyValueError::new_err("expected tensor operands")),
        };
        let refs: Vec<_> = inputs.iter().map(|x| &x.inner).collect();
        py.detach(|| apply(ExclusiveOperand::Read(&refs)))
    }
}
