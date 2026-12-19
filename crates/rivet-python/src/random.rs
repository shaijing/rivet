use std::sync::Mutex;

use pyo3::{exceptions::PyValueError, prelude::*, types::PyList};

use rivet_core::Generator;
use rivet_data::{OpKey, RandomContext, SampleKey};
use rivet_vision::pipeline::op::SampleContext;

use crate::{error::to_py_err, tensor::PyTensor};

#[pyclass(name = "Generator", module = "rivet", frozen)]
pub(crate) struct PyGenerator(Mutex<Generator>);

impl PyGenerator {
    pub(crate) fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, Generator>> {
        self.0
            .lock()
            .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("generator lock poisoned"))
    }
}

#[pymethods]
impl PyGenerator {
    #[new]
    fn new(seed: u64) -> Self {
        Self(Mutex::new(Generator::new(seed)))
    }

    fn next_u64(&self) -> PyResult<u64> {
        Ok(self.lock()?.next_u64())
    }
    fn next_u32(&self) -> PyResult<u32> {
        Ok(self.lock()?.next_u32())
    }
    fn next_f32(&self) -> PyResult<f32> {
        Ok(self.lock()?.next_f32())
    }
    fn next_f64(&self) -> PyResult<f64> {
        Ok(self.lock()?.next_f64())
    }

    fn gen_bool(&self, probability: f64) -> PyResult<bool> {
        self.lock()?
            .gen_bool(probability)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn gen_range_usize(&self, start: usize, end: usize) -> PyResult<usize> {
        self.lock()?
            .gen_range_usize(start..end)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Shuffle a Python list in place using the same draws as Tensor.randperm on CPU.
    fn shuffle(&self, items: &Bound<'_, PyList>) -> PyResult<()> {
        let mut values: Vec<_> = items.iter().collect();
        self.lock()?.shuffle(&mut values);
        items.set_slice(0, items.len(), PyList::new(items.py(), values)?.as_any())
    }

    #[staticmethod]
    fn from_entropy() -> PyResult<Self> {
        Generator::from_entropy()
            .map(|g| Self(Mutex::new(g)))
            .map_err(to_py_err)
    }

    #[getter]
    fn state(&self) -> PyResult<u64> {
        Ok(self.lock()?.state())
    }

    fn set_state(&self, state: u64) -> PyResult<()> {
        self.lock()?.set_state(state);
        Ok(())
    }

    fn fork(&self, stream: u64) -> PyResult<Self> {
        Ok(Self(Mutex::new(self.lock()?.fork(stream))))
    }
}

#[derive(FromPyObject)]
enum StreamKey {
    Name(String),
    NamedOccurrence((String, u32)),
}

impl From<StreamKey> for OpKey {
    fn from(key: StreamKey) -> Self {
        match key {
            StreamKey::Name(name) => Self::from_parts(&name, 0),
            StreamKey::NamedOccurrence((name, occurrence)) => Self::from_parts(&name, occurrence),
        }
    }
}

/// Semantic seed derivation for data pipelines. Each call returns a new generator.
#[pyclass(name = "RandomContext", module = "rivet", frozen)]
pub(crate) struct PyRandomContext(RandomContext);

#[pymethods]
impl PyRandomContext {
    #[new]
    #[pyo3(signature = (seed, epoch=0))]
    fn new(seed: u64, epoch: u64) -> Self {
        Self(RandomContext::new(seed).with_epoch(epoch))
    }

    #[getter]
    fn global_seed(&self) -> u64 {
        self.0.global_seed()
    }

    #[getter]
    fn epoch(&self) -> u64 {
        self.0.epoch()
    }

    fn with_epoch(&self, epoch: u64) -> Self {
        Self(self.0.with_epoch(epoch))
    }

    fn sampler_stream(&self) -> PyGenerator {
        PyGenerator(Mutex::new(self.0.sampler_stream()))
    }

    fn tensor_stream(&self) -> PyGenerator {
        PyGenerator(Mutex::new(self.0.tensor_stream()))
    }

    /// Return one i64 stream state per logical ID, preserving shape and device.
    #[pyo3(signature=(samples,op,occurrence=0))]
    fn batch_states(
        &self,
        py: Python<'_>,
        samples: &PyTensor,
        op: &str,
        occurrence: u32,
    ) -> PyResult<PyTensor> {
        let key = OpKey::from_parts(op, occurrence);
        py.detach(|| SampleContext::batch_states(self.0, &samples.inner, key))
            .map(PyTensor::from)
            .map_err(to_py_err)
    }

    /// Derive streams together in order. Keys are names or (name, occurrence) pairs.
    fn batch_states_many(
        &self,
        py: Python<'_>,
        samples: &PyTensor,
        ops: Vec<StreamKey>,
    ) -> PyResult<Vec<PyTensor>> {
        let keys: Vec<_> = ops.into_iter().map(OpKey::from).collect();
        py.detach(|| SampleContext::batch_states_many(self.0, &samples.inner, &keys))
            .map(|states| states.into_iter().map(PyTensor::from).collect())
            .map_err(to_py_err)
    }

    #[pyo3(signature = (sample, op, occurrence=0))]
    fn stream(&self, sample: u64, op: &str, occurrence: u32) -> PyGenerator {
        PyGenerator(Mutex::new(self.0.stream(
            SampleKey::from_u64(sample),
            OpKey::from_parts(op, occurrence),
        )))
    }
}
