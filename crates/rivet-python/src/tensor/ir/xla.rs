use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict, PyList, PyTuple},
};

use crate::tensor::ir::{
    Callback, FrozenProgram, Program, PyTensor, Structure, args, input_error, spec_dict,
};

mod arguments;

fn error(err: rivet_xla::Error) -> PyErr {
    match err {
        rivet_xla::Error::Tensor(e) => input_error(e),
        rivet_xla::Error::Signature(_)
        | rivet_xla::Error::Donation(..)
        | rivet_xla::Error::BufferInput(_)
        | rivet_xla::Error::Input(_)
        | rivet_xla::Error::ByteLength { .. }
        | rivet_xla::Error::Arity { .. }
        | rivet_xla::Error::DeviceMismatch
        | rivet_xla::Error::InvalidDevice(_) => PyValueError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

#[pyclass(module = "rivet")]
struct XlaBuffer(rivet_xla::XlaBuffer);

fn wait_tensor(py: Python<'_>, tensor: &rivet_core::Tensor) -> PyResult<()> {
    if tensor.is_ready().map_err(input_error)? {
        return Ok(());
    }
    py.detach(|| tensor.block_until_ready())
        .map_err(input_error)
}

/// Wait for a tensor or flat list/tuple of tensors and return the same object.
#[pyfunction]
fn block_until_ready<'py>(outputs: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = outputs.py();
    if let Ok(tensor) = outputs.cast::<PyTensor>() {
        wait_tensor(py, &tensor.get().inner)?;
    } else {
        // Only retain pending producers across GIL release. Keep errors
        // in order so the Rust group wait observes every producer.
        let mut pending = Vec::new();
        let mut visit = |item: Bound<'py, PyAny>| -> PyResult<()> {
            let tensor = &item.cast::<PyTensor>()?.get().inner;
            if !matches!(tensor.is_ready(), Ok(true)) {
                pending.push(tensor.clone());
            }
            Ok(())
        };
        if let Ok(tuple) = outputs.cast::<PyTuple>() {
            tuple.iter().try_for_each(&mut visit)?;
        } else {
            outputs.cast::<PyList>()?.iter().try_for_each(visit)?;
        }
        if !pending.is_empty() {
            py.detach(|| rivet_core::Tensor::block_until_ready_many(&pending))
                .map_err(input_error)?;
        }
    }
    Ok(outputs.clone())
}

#[pymethods]
impl PyTensor {
    fn is_ready(&self) -> PyResult<bool> {
        self.inner.is_ready().map_err(input_error)
    }

    fn block_until_ready<'py>(
        slf: PyRef<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<PyRef<'py, Self>> {
        wait_tensor(py, &slf.inner)?;
        Ok(slf)
    }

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
    fn is_donated(&self) -> bool {
        self.0.is_donated()
    }
    fn is_ready(&self) -> PyResult<bool> {
        self.0.is_ready().map_err(error)
    }
    fn block_until_ready<'py>(
        slf: PyRef<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<PyRef<'py, Self>> {
        let x = &slf.0;
        if !x.is_ready().map_err(error)? {
            py.detach(|| x.block_until_ready()).map_err(error)?;
        }
        Ok(slf)
    }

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

// Keep an exclusive Python borrow on each donor while the GIL is released.
// Validation and tracing failures restore handles that Rust did not consume.
fn with_buffers<T>(
    inputs: &Bound<'_, PyTuple>,
    indices: &[usize],
    run: impl FnOnce(&mut [rivet_xla::XlaBuffer]) -> PyResult<T>,
) -> PyResult<T> {
    let mut values = inputs.clone().into_any();
    if inputs.len() == 1 {
        let first = inputs.get_item(0)?;
        if first.is_instance_of::<PyList>() || first.is_instance_of::<PyTuple>() {
            values = first;
        }
    }
    let handles = values
        .try_iter()?
        .map(|v| v?.cast_into::<XlaBuffer>().map_err(PyErr::from))
        .collect::<PyResult<Vec<_>>>()?;
    let mut donors = Vec::with_capacity(indices.len());
    for &i in indices {
        let h = handles
            .get(i)
            .ok_or_else(|| PyValueError::new_err("invalid donation index"))?;
        if handles.iter().filter(|other| other.is(h)).count() != 1
            || donors.iter().any(|(j, _)| *j == i)
        {
            return Err(PyValueError::new_err("duplicate donation input"));
        }
        let donor = h.try_borrow_mut()?;
        if donor.0.is_donated() {
            return Err(error(rivet_xla::Error::Donated));
        }
        donors.push((i, donor));
    }
    let mut buffers = handles
        .iter()
        .enumerate()
        .map(|(i, h)| {
            if let Some((_, donor)) = donors.iter().find(|(j, _)| *j == i) {
                Ok(donor.0.clone())
            } else {
                Ok(h.try_borrow()?.0.clone())
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    for (i, donor) in &mut donors {
        buffers[*i] = donor.0.take().map_err(error)?;
    }
    let result = run(&mut buffers);
    for (i, mut donor) in donors {
        std::mem::swap(&mut buffers[i], &mut donor.0);
    }
    result
}

#[pyclass(module = "rivet", frozen)]
struct XlaClient(rivet_xla::XlaClient);

#[pyclass(module = "rivet", frozen)]
struct XlaExecutable {
    inner: rivet_xla::XlaExecutable,
    output: Structure,
}

#[pymethods]
impl XlaClient {
    /// Successful PJRT Execute submissions on this thread across all clients and devices.
    #[staticmethod]
    fn thread_execute_count() -> u64 {
        rivet_xla::XlaClient::thread_execute_count()
    }

    /// Process-wide CPU pool statistics and counts of submitted donations.
    #[staticmethod]
    fn cpu_pool_info() -> std::collections::HashMap<&'static str, usize> {
        let info = rivet_xla::XlaClient::cpu_pool_info();
        std::collections::HashMap::from([
            ("capacity_bytes", info.capacity_bytes),
            ("cached_bytes", info.cached_bytes),
            ("hits", info.hits),
            ("misses", info.misses),
            ("donations", info.donations),
        ])
    }

    /// Limit idle CPU buffer bytes. Zero flushes and disables retention.
    #[staticmethod]
    fn set_cpu_pool_capacity(bytes: usize) {
        rivet_xla::XlaClient::set_cpu_pool_capacity(bytes)
    }

    /// Set process-wide CPU dispatch before first XLA CPU use. Defaults to async.
    #[staticmethod]
    fn set_cpu_async_dispatch(enabled: bool) -> PyResult<()> {
        rivet_xla::XlaClient::set_cpu_async_dispatch(enabled).map_err(error)
    }

    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.0.synchronize()).map_err(error)
    }

    #[staticmethod]
    fn cpu(py: Python<'_>) -> PyResult<Self> {
        py.detach(rivet_xla::XlaClient::cpu)
            .map(Self)
            .map_err(error)
    }

    #[staticmethod]
    fn cuda_device_count(py: Python<'_>) -> PyResult<usize> {
        py.detach(rivet_xla::XlaClient::cuda_device_count)
            .map_err(error)
    }

    #[staticmethod]
    #[pyo3(signature=(index=0))]
    fn cuda(py: Python<'_>, index: usize) -> PyResult<Self> {
        py.detach(|| rivet_xla::XlaClient::cuda(index))
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn device(&self) -> String {
        super::super::device_name(self.0.device())
    }

    /// Borrow immutable bytes on CPU. The selected region must be 64-byte aligned.
    #[pyo3(signature=(data, shape, dtype, *, offset=0))]
    fn import_external_buffer(
        &self,
        py: Python<'_>,
        data: Py<PyBytes>,
        shape: Vec<usize>,
        dtype: &str,
        offset: usize,
    ) -> PyResult<XlaBuffer> {
        let dtype = super::super::dtype_from_name(dtype)?;
        let end = shape
            .iter()
            .try_fold(dtype.size_in_bytes(), |size, &n| size.checked_mul(n))
            .and_then(|size| offset.checked_add(size))
            .filter(|&end| end <= data.as_bytes(py).len())
            .ok_or_else(|| PyValueError::new_err("external buffer region out of bounds"))?;
        self.0
            .import_external_buffer(
                std::sync::Arc::new(data),
                |owner| &owner.as_bytes(py)[offset..end],
                &shape,
                dtype,
            )
            .map(XlaBuffer)
            .map_err(error)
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

    #[pyo3(signature=(f=None, *, static_argnums=None, static_argnames=None))]
    fn jit(
        &self,
        py: Python<'_>,
        f: Option<&Bound<'_, PyAny>>,
        static_argnums: Option<&Bound<'_, PyAny>>,
        static_argnames: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        arguments::decorate(py, Some(self.0.clone()), f, static_argnums, static_argnames)
    }

    /// Process-wide single-primitive executable cache, independent of client JIT caches.
    #[staticmethod]
    fn primitive_cache_info() -> CacheInfo {
        CacheInfo(rivet_xla::XlaClient::primitive_cache_info())
    }

    /// Release cached single-primitive executables and reset their counters.
    #[staticmethod]
    fn clear_primitive_cache(py: Python<'_>) {
        py.detach(rivet_xla::XlaClient::clear_primitive_cache)
    }

    fn cache_info(&self) -> CacheInfo {
        CacheInfo(self.0.cache_info())
    }
    fn clear_cache(&self) {
        self.0.clear_cache()
    }

    /// Register a trusted native XLA FFI v4 capsule. Keep its library loaded for process lifetime.
    fn register_cpu_handler(
        &self,
        name: &str,
        handler: &Bound<'_, pyo3::types::PyCapsule>,
    ) -> PyResult<()> {
        self.register_callback(name, handler, false)
    }

    /// Register a trusted native XLA FFI v4 capsule. Keep its library loaded for process lifetime.
    fn register_cuda_handler(
        &self,
        name: &str,
        handler: &Bound<'_, pyo3::types::PyCapsule>,
    ) -> PyResult<()> {
        self.register_callback(name, handler, true)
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
            output: program.output.clone(),
        })
    }
}

#[pymethods]
impl XlaExecutable {
    #[getter]
    fn has_runtime_checks(&self) -> bool {
        self.inner.has_runtime_checks()
    }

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
    #[pyo3(signature=(*inputs, donate_argnums=None))]
    fn run_buffers(
        &self,
        inputs: &Bound<'_, PyTuple>,
        donate_argnums: Option<Vec<usize>>,
    ) -> PyResult<Py<PyAny>> {
        let indices = donate_argnums.as_deref().unwrap_or_default();
        let py = inputs.py();
        let ys = with_buffers(inputs, indices, |xs| {
            py.detach(|| self.inner.run_buffers_donating(xs, indices))
                .map_err(error)
        })?;
        self.output.pack_items(py, ys.into_iter().map(XlaBuffer))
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
struct CacheInfo(rivet_core::backend::xla::cache::CacheInfo);

#[pymethods]
impl CacheInfo {
    #[getter]
    fn compilations(&self) -> usize {
        self.0.compilations
    }
    #[getter]
    fn last_miss(&self) -> Option<&'static str> {
        self.0.last_miss
    }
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
    selectors: arguments::Selectors,
    signature: std::sync::OnceLock<Py<PyAny>>,
    cache: rivet_xla::JitCache<Structure>,
}

#[pymethods]
impl Jit {
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if let Some(signature) = self.signature.get() {
            visit.call(signature)?;
        }
        visit.call(&self.f)
    }

    fn cache_info(&self) -> CacheInfo {
        CacheInfo(self.cache.cache_info())
    }
    fn clear_cache(&self) {
        self.cache.clear_cache()
    }

    #[pyo3(signature=(*inputs, **kwargs))]
    fn __call__(
        &self,
        inputs: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        if !self.selectors.empty() || kwargs.is_some() {
            return self.mixed_call(inputs, kwargs);
        }
        // Keep the common all-tensor path allocation-free apart from unpacking.
        let xs = match args(inputs) {
            Ok(values) => values,
            Err(_) => return self.mixed_call(inputs, kwargs),
        };
        let mut callback_error = None;
        let result = inputs.py().detach(|| {
            self.cache
                .run(&xs, |ts| self.trace(ts, &mut callback_error))
        });
        let (ys, output) = result.map_err(|e| callback_error.unwrap_or_else(|| error(e)))?;
        output.pack(inputs.py(), ys)
    }

    #[pyo3(signature=(*inputs, donate_argnums=None))]
    fn run_buffers(
        &self,
        inputs: &Bound<'_, PyTuple>,
        donate_argnums: Option<Vec<usize>>,
    ) -> PyResult<Py<PyAny>> {
        let indices = donate_argnums.as_deref().unwrap_or_default();
        let py = inputs.py();
        let (ys, output) = with_buffers(inputs, indices, |xs| {
            let mut callback_error = None;
            let result = py.detach(|| {
                self.cache
                    .run_buffers_donating(xs, indices, |ts| self.trace(ts, &mut callback_error))
            });
            result.map_err(|e| callback_error.unwrap_or_else(|| error(e)))
        })?;
        output.pack_items(py, ys.into_iter().map(XlaBuffer))
    }
}

impl Jit {
    fn new(
        f: &Bound<'_, PyAny>,
        cache: rivet_xla::JitCache<Structure>,
        selectors: arguments::Selectors,
    ) -> PyResult<Self> {
        if !f.is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "jit expects a callable",
            ));
        }
        Ok(Jit {
            selectors,
            signature: Default::default(),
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
#[pyo3(signature=(f=None, *, static_argnums=None, static_argnames=None))]
fn jit(
    py: Python<'_>,
    f: Option<&Bound<'_, PyAny>>,
    static_argnums: Option<&Bound<'_, PyAny>>,
    static_argnames: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    arguments::decorate(py, None, f, static_argnums, static_argnames)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(jit, m)?)?;
    m.add_function(wrap_pyfunction!(block_until_ready, m)?)?;
    m.add_class::<XlaBuffer>()?;
    m.add_class::<Jit>()?;
    m.add_class::<CacheInfo>()?;
    m.add_class::<XlaClient>()?;
    m.add_class::<XlaExecutable>()
}

impl XlaClient {
    fn register_callback(
        &self,
        name: &str,
        handler: &Bound<'_, pyo3::types::PyCapsule>,
        cuda: bool,
    ) -> PyResult<()> {
        use pyo3::ffi;
        let capsule = handler.as_ptr();
        // SAFETY: the capsule is live. Accept the XLA name and the unnamed
        // capsules produced by jax.ffi.pycapsule. The user supplies trusted
        // native code with the XLA FFI ABI, just as for loading a PJRT plugin.
        unsafe {
            let key = c"xla._CUSTOM_CALL_TARGET".as_ptr();
            let key = if ffi::PyCapsule_IsValid(capsule, key) != 0 {
                key
            } else if ffi::PyCapsule_IsValid(capsule, std::ptr::null()) != 0 {
                std::ptr::null()
            } else {
                return Err(PyValueError::new_err("expected an XLA FFI capsule"));
            };
            let ptr = ffi::PyCapsule_GetPointer(capsule, key);
            if ptr.is_null() {
                return Err(PyErr::fetch(handler.py()));
            }
            let callback =
                std::mem::transmute::<*mut std::ffi::c_void, rivet_xla::ffi::CpuCallback>(ptr);
            if cuda {
                self.0.register_cuda_callback(name, callback)
            } else {
                self.0.register_cpu_callback(name, callback)
            }
            .map_err(error)?;
        }
        // PJRT has no unregister operation. Keep the capsule alive with the target.
        std::mem::forget(handler.clone().unbind());
        Ok(())
    }
}
