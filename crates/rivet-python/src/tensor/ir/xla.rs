use super::{Callback, FrozenProgram, Program, PyTensor, Structure, args, input_error, spec_dict};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict, PyList, PyTuple},
};
use rivet_xla as xla;

fn error(err: xla::Error) -> PyErr {
    match err {
        xla::Error::Tensor(e) => input_error(e),
        xla::Error::Signature(_)
        | xla::Error::BufferInput(_)
        | xla::Error::Input(_)
        | xla::Error::ByteLength { .. }
        | xla::Error::Arity { .. }
        | xla::Error::DeviceMismatch
        | xla::Error::InvalidDevice(_) => PyValueError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

#[pyclass(module = "rivet", frozen)]
struct XlaBuffer(xla::XlaBuffer);

#[pymethods]
impl PyTensor {
    /// Share an exact PJRT allocation or pack the view on its current XLA device.
    fn to_pjrt_buffer(&self, py: Python<'_>) -> PyResult<XlaBuffer> {
        let buffer = py
            .detach(|| self.inner.to_pjrt_buffer())
            .map_err(input_error)?;
        Ok(XlaBuffer(buffer.into()))
    }
}

#[pymethods]
impl XlaBuffer {
    fn spec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        spec_dict(py, self.0.spec())
    }
    #[getter]
    fn device(&self) -> String {
        super::super::device_name(&self.0.spec().device)
    }
    #[getter]
    fn dtype(&self) -> &'static str {
        self.0.spec().dtype.name()
    }
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.spec().dims())
    }
    /// Download native-endian, row-major bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let data = py.detach(|| self.0.to_bytes()).map_err(error)?;
        Ok(PyBytes::new(py, &data))
    }

    /// Share this PJRT allocation with a Rivet Tensor.
    fn to_device_tensor(&self) -> PyResult<PyTensor> {
        self.0.to_device_tensor().map(PyTensor::from).map_err(error)
    }
    fn to_tensor(&self, py: Python<'_>) -> PyResult<PyTensor> {
        py.detach(|| self.0.to_tensor())
            .map(PyTensor::from)
            .map_err(error)
    }
}

fn buffer_args(inputs: &Bound<'_, PyTuple>) -> PyResult<Vec<xla::XlaBuffer>> {
    let mut values = inputs.clone().into_any();
    if inputs.len() == 1 {
        let first = inputs.get_item(0)?;
        if first.is_instance_of::<PyList>() || first.is_instance_of::<PyTuple>() {
            values = first;
        }
    }
    values
        .try_iter()?
        .map(|v| Ok(v?.extract::<PyRef<'_, XlaBuffer>>()?.0.clone()))
        .collect()
}

#[pyclass(module = "rivet", frozen)]
struct XlaClient(xla::XlaClient);

#[pyclass(module = "rivet", frozen)]
struct XlaExecutable {
    inner: xla::XlaExecutable,
    output: Structure,
}

#[pymethods]
impl XlaClient {
    #[staticmethod]
    fn cpu(py: Python<'_>) -> PyResult<Self> {
        py.detach(xla::XlaClient::cpu).map(Self).map_err(error)
    }

    #[staticmethod]
    fn cuda_device_count(py: Python<'_>) -> PyResult<usize> {
        py.detach(xla::XlaClient::cuda_device_count).map_err(error)
    }

    #[staticmethod]
    #[pyo3(signature=(index=0))]
    fn cuda(py: Python<'_>, index: usize) -> PyResult<Self> {
        py.detach(|| xla::XlaClient::cuda(index))
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn device(&self) -> String {
        super::super::device_name(self.0.device())
    }

    /// Upload native-endian, row-major bytes without constructing a Tensor.
    fn put_bytes(
        &self,
        py: Python<'_>,
        data: &[u8],
        shape: Vec<usize>,
        dtype: &str,
    ) -> PyResult<XlaBuffer> {
        let dtype = super::super::dtype_from_name(dtype)?;
        py.detach(|| self.0.put_bytes(data, &shape, dtype))
            .map(XlaBuffer)
            .map_err(error)
    }

    fn put(&self, py: Python<'_>, x: &PyTensor) -> PyResult<XlaBuffer> {
        let x = x.inner.clone();
        py.detach(|| self.0.put(&x)).map(XlaBuffer).map_err(error)
    }

    fn jit(&self, f: &Bound<'_, PyAny>) -> PyResult<Jit> {
        Jit::new(f, xla::JitCache::new(self.0.clone()))
    }

    /// Process-wide single-primitive executable cache, independent of client JIT caches.
    #[staticmethod]
    fn primitive_cache_info() -> CacheInfo {
        CacheInfo(xla::XlaClient::primitive_cache_info())
    }

    /// Release cached single-primitive executables and reset their counters.
    #[staticmethod]
    fn clear_primitive_cache(py: Python<'_>) {
        py.detach(xla::XlaClient::clear_primitive_cache)
    }

    fn cache_info(&self) -> CacheInfo {
        CacheInfo(self.0.cache_info())
    }
    fn clear_cache(&self) {
        self.0.clear_cache()
    }

    #[getter]
    fn platform_name(&self) -> PyResult<String> {
        self.0.platform_name().map_err(error)
    }

    fn compile(&self, program: &Bound<'_, PyAny>) -> PyResult<XlaExecutable> {
        let py = program.py();
        if let Ok(p) = program.extract::<PyRef<'_, Program>>() {
            let frozen = p.freeze()?;
            self.compile_frozen(py, &frozen)
        } else {
            self.compile_frozen(py, &*program.extract::<PyRef<'_, FrozenProgram>>()?)
        }
    }

    /// Compile standalone MLIR text. Inputs and results use CPU storage.
    fn compile_stablehlo(&self, py: Python<'_>, text: &str) -> PyResult<XlaExecutable> {
        let inner = py
            .detach(|| self.0.compile_stablehlo(text))
            .map_err(error)?;
        let output = if inner.outputs().len() == 1 {
            Structure::Single
        } else {
            Structure::Tuple
        };
        Ok(XlaExecutable { inner, output })
    }

    fn compile_frozen(&self, py: Python<'_>, program: &FrozenProgram) -> PyResult<XlaExecutable> {
        let inner = py
            .detach(|| self.0.compile_frozen(&program.inner))
            .map_err(error)?;
        Ok(XlaExecutable {
            inner,
            output: program.output,
        })
    }
}

#[pymethods]
impl XlaExecutable {
    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .inputs()
            .iter()
            .map(|s| spec_dict(py, s))
            .collect()
    }
    #[getter]
    fn outputs<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .outputs()
            .iter()
            .map(|s| spec_dict(py, s))
            .collect()
    }
    #[pyo3(signature=(*inputs))]
    fn run_buffers(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let xs = buffer_args(inputs)?;
        let ys = inputs
            .py()
            .detach(|| self.inner.run_buffers(&xs))
            .map_err(error)?;
        self.output
            .pack_items(inputs.py(), ys.into_iter().map(XlaBuffer))
    }

    #[pyo3(signature=(*inputs))]
    fn run(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let xs = args(inputs)?;
        let ys = inputs.py().detach(|| self.inner.run(&xs)).map_err(error)?;
        self.output.pack(inputs.py(), ys)
    }
    #[pyo3(signature=(*inputs))]
    fn __call__(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.run(inputs)
    }
}

#[pyclass(module = "rivet", frozen)]
struct CacheInfo(xla::CacheInfo);

#[pymethods]
impl CacheInfo {
    #[getter]
    fn hits(&self) -> usize {
        self.0.hits
    }
    #[getter]
    fn misses(&self) -> usize {
        self.0.misses
    }
    #[getter]
    fn size(&self) -> usize {
        self.0.size
    }
    #[getter]
    fn capacity(&self) -> usize {
        self.0.capacity
    }
    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

#[pyclass(module = "rivet", frozen)]
struct Jit {
    f: Py<PyAny>,
    cache: xla::JitCache<Structure>,
}

#[pymethods]
impl Jit {
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.f)
    }

    fn cache_info(&self) -> CacheInfo {
        CacheInfo(self.cache.cache_info())
    }
    fn clear_cache(&self) {
        self.cache.clear_cache()
    }

    #[pyo3(signature=(*inputs))]
    fn __call__(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let xs = args(inputs)?;
        let mut callback_error = None;
        let result = inputs.py().detach(|| {
            self.cache
                .run(&xs, |ts| self.trace(ts, &mut callback_error))
        });
        let (ys, output) = result.map_err(|e| callback_error.unwrap_or_else(|| error(e)))?;
        output.pack(inputs.py(), ys)
    }

    #[pyo3(signature=(*inputs))]
    fn run_buffers(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let xs = buffer_args(inputs)?;
        let mut callback_error = None;
        let result = inputs.py().detach(|| {
            self.cache
                .run_buffers(&xs, |ts| self.trace(ts, &mut callback_error))
        });
        let (ys, output) = result.map_err(|e| callback_error.unwrap_or_else(|| error(e)))?;
        output.pack_items(inputs.py(), ys.into_iter().map(XlaBuffer))
    }
}

impl Jit {
    fn new(f: &Bound<'_, PyAny>, cache: xla::JitCache<Structure>) -> PyResult<Self> {
        if !f.is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "jit expects a callable",
            ));
        }
        Ok(Jit {
            f: f.clone().unbind(),
            cache,
        })
    }

    fn trace(
        &self,
        ts: &[rivet_core::Tensor],
        callback_error: &mut Option<PyErr>,
    ) -> rivet_core::Result<(Vec<rivet_core::Tensor>, Structure)> {
        // Waiting on another trace must release the GIL. Reattach only on a
        // miss, on this same thread so the Rust transform stack is preserved.
        Python::attach(|py| {
            let mut cb = Callback::new(self.f.bind(py));
            match cb.call(ts) {
                Ok(values) => Ok((values, cb.output)),
                Err(e) => {
                    *callback_error = cb.take_error();
                    Err(e)
                }
            }
        })
    }
}

#[pyfunction]
fn jit(f: &Bound<'_, PyAny>) -> PyResult<Jit> {
    Jit::new(f, xla::JitCache::default())
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(jit, m)?)?;
    m.add_class::<XlaBuffer>()?;
    m.add_class::<Jit>()?;
    m.add_class::<CacheInfo>()?;
    m.add_class::<XlaClient>()?;
    m.add_class::<XlaExecutable>()
}
