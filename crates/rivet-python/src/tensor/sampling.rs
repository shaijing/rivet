use rivet_core::Generator;

use crate::random::PyGenerator;
use crate::tensor::*;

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
    #[pyo3(signature=(shape,*,dtype="float32",device="cpu",seed=None,generator=None))]
    fn rand(
        py: Python<'_>,
        shape: Vec<usize>,
        dtype: &str,
        device: &str,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        let device = device_from_name(device)?;
        draw(py, seed, generator, |g| {
            Tensor::rand(shape, dtype, &device, g)
        })
    }
    #[staticmethod]
    #[pyo3(signature=(shape,*,dtype="float32",device="cpu",seed=None,generator=None))]
    fn randn(
        py: Python<'_>,
        shape: Vec<usize>,
        dtype: &str,
        device: &str,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        let device = device_from_name(device)?;
        draw(py, seed, generator, |g| {
            Tensor::randn(shape, dtype, &device, g)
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
    #[pyo3(signature=(low,high,shape,*,dtype="int64",device="cpu",seed=None,generator=None))]
    fn randint(
        py: Python<'_>,
        low: i128,
        high: i128,
        shape: Vec<usize>,
        dtype: &str,
        device: &str,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        let dtype = dtype_from_name(dtype)?;
        let device = device_from_name(device)?;
        draw(py, seed, generator, |g| {
            Tensor::randint(low, high, shape, dtype, &device, g)
        })
    }
    #[staticmethod]
    #[pyo3(signature=(n,*,device="cpu",seed=None,generator=None))]
    fn randperm(
        py: Python<'_>,
        n: usize,
        device: &str,
        seed: Option<u64>,
        generator: Option<&PyGenerator>,
    ) -> PyResult<Self> {
        let device = device_from_name(device)?;
        draw(py, seed, generator, |g| Tensor::randperm(n, &device, g))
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

pub(super) fn pair((values, state): (Tensor, Tensor)) -> (PyTensor, PyTensor) {
    (values.into(), state.into())
}

#[pymethods]
impl PyTensor {
    /// Mix i64 words using the SplitMix64 finalizer.
    fn rng_mix(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.inner.rng_mix())
            .map(Self::from)
            .map_err(input_error)
    }

    /// Create a scalar state for pure draws returning (samples, next_state).
    #[staticmethod]
    #[pyo3(signature=(seed, *, device="cpu"))]
    fn rng_state(py: Python<'_>, seed: u64, device: &str) -> PyResult<Self> {
        let device = device_from_name(device)?;
        py.detach(|| Tensor::rng_state(seed, &device))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(shape, *, dtype="float32"))]
    fn rng_rand(&self, py: Python<'_>, shape: Vec<usize>, dtype: &str) -> PyResult<(Self, Self)> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| self.inner.rng_rand(shape, dtype))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(shape, *, dtype="float32"))]
    fn rng_randn(&self, py: Python<'_>, shape: Vec<usize>, dtype: &str) -> PyResult<(Self, Self)> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| self.inner.rng_randn(shape, dtype))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(low, high, shape, *, dtype="int64"))]
    fn rng_randint(
        &self,
        py: Python<'_>,
        low: i128,
        high: i128,
        shape: Vec<usize>,
        dtype: &str,
    ) -> PyResult<(Self, Self)> {
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| self.inner.rng_randint(low, high, shape, dtype))
            .map(pair)
            .map_err(input_error)
    }

    fn rng_randperm(&self, py: Python<'_>, n: usize) -> PyResult<(Self, Self)> {
        py.detach(|| self.inner.rng_randperm(n))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(weights, num_samples, replacement=false))]
    fn rng_multinomial(
        &self,
        py: Python<'_>,
        weights: &Self,
        num_samples: usize,
        replacement: bool,
    ) -> PyResult<(Self, Self)> {
        py.detach(|| {
            self.inner
                .rng_multinomial(&weights.inner, num_samples, replacement)
        })
        .map(pair)
        .map_err(input_error)
    }

    fn rng_categorical(&self, py: Python<'_>, weights: &Self) -> PyResult<(Self, Self)> {
        py.detach(|| self.inner.rng_categorical(&weights.inner))
            .map(pair)
            .map_err(input_error)
    }
}
