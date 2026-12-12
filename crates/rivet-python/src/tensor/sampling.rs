use super::*;
use rivet_core::Generator;
use std::sync::Mutex;

#[pyclass(name = "Generator", module = "rivet", frozen)]
pub(crate) struct PyGenerator(Mutex<Generator>);

impl PyGenerator {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, Generator>> {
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

    #[staticmethod]
    fn for_epoch(seed: u64, epoch: u64) -> Self {
        Self(Mutex::new(Generator::for_epoch(seed, epoch)))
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

fn draw(
    py: Python<'_>,
    seed: Option<u64>,
    generator: Option<&PyGenerator>,
    f: impl FnOnce(&mut Generator) -> rivet_core::Result<Tensor> + Send,
) -> PyResult<PyTensor> {
    if seed.is_some() && generator.is_some() {
        return Err(PyValueError::new_err("pass either seed or generator"));
    }
    py.detach(|| {
        let tensor = if let Some(g) = generator {
            let mut stream = g.lock()?;
            f(&mut stream)
        } else {
            let mut local = match seed {
                Some(seed) => Generator::new(seed),
                None => Generator::from_entropy().map_err(to_py_err)?,
            };
            f(&mut local)
        };
        tensor.map(PyTensor::from).map_err(input_error)
    })
}

#[pymethods]
impl PyTensor {
    #[staticmethod]
    #[pyo3(signature=(shape,*,dtype="float32",seed=None,generator=None))]
    fn rand(
        py: Python<'_>,
        shape: Vec<usize>,
        dtype: &str,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        draw(py, seed, generator, |g| {
            Tensor::rand(shape, dtype, &Device::Cpu, g)
        })
    }
    #[staticmethod]
    #[pyo3(signature=(shape,*,dtype="float32",seed=None,generator=None))]
    fn randn(
        py: Python<'_>,
        shape: Vec<usize>,
        dtype: &str,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        draw(py, seed, generator, |g| {
            Tensor::randn(shape, dtype, &Device::Cpu, g)
        })
    }
    #[pyo3(signature=(*,seed=None,generator=None))]
    fn rand_like(
        &self,
        py: Python<'_>,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        draw(py, seed, generator, |g| self.inner.rand_like(g))
    }
    #[pyo3(signature=(*,seed=None,generator=None))]
    fn randn_like(
        &self,
        py: Python<'_>,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        draw(py, seed, generator, |g| self.inner.randn_like(g))
    }
    #[staticmethod]
    #[pyo3(signature=(low,high,shape,*,dtype="int64",seed=None,generator=None))]
    fn randint(
        py: Python<'_>,
        low: i128,
        high: i128,
        shape: Vec<usize>,
        dtype: &str,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        draw(py, seed, generator, |g| {
            Tensor::randint(low, high, shape, dtype, &Device::Cpu, g)
        })
    }
    #[staticmethod]
    #[pyo3(signature=(n,*,seed=None,generator=None))]
    fn randperm(
        py: Python<'_>,
        n: usize,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        draw(py, seed, generator, |g| {
            Tensor::randperm(n, &Device::Cpu, g)
        })
    }
    #[pyo3(signature=(*,seed=None,generator=None))]
    fn categorical(
        &self,
        py: Python<'_>,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        draw(py, seed, generator, |g| self.inner.categorical(g))
    }
    #[pyo3(signature=(num_samples, replacement=false, *,seed=None,generator=None))]
    fn multinomial(
        &self,
        py: Python<'_>,
        num_samples: usize,
        replacement: bool,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        draw(py, seed, generator, |g| {
            self.inner.multinomial(num_samples, replacement, g)
        })
    }
}
