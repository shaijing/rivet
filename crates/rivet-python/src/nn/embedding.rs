use crate::{
    error::to_py_err,
    random::PyRandomKey,
    tensor::{PyTensor, device_from_name, dtype_from_name},
};
use pyo3::prelude::*;
use rivet_nn::Module;
use rivet_nn::StatefulModule;

#[pyclass(name = "Embedding", module = "rivet.nn")]
pub(super) struct PyEmbedding(pub(super) rivet_nn::Embedding);

#[pymethods]
impl PyEmbedding {
    #[new]
    #[pyo3(signature = (num_embeddings, embedding_dim, key, *, dtype="float32", device="cpu"))]
    fn new(
        num_embeddings: usize,
        embedding_dim: usize,
        key: &PyRandomKey,
        dtype: &str,
        device: &str,
    ) -> PyResult<Self> {
        rivet_nn::Embedding::new(
            num_embeddings,
            embedding_dim,
            dtype_from_name(dtype)?,
            &device_from_name(device)?,
            key.0,
        )
        .map(Self)
        .map_err(to_py_err)
    }

    #[getter]
    fn weight(&self) -> PyTensor {
        self.0.weight.clone().into()
    }

    #[setter]
    fn set_weight(&mut self, weight: &PyTensor) {
        self.0.weight = weight.inner.clone();
    }

    fn forward(&self, input: &PyTensor) -> PyResult<PyTensor> {
        self.0
            .forward(&input.inner)
            .map(Into::into)
            .map_err(to_py_err)
    }

    fn __call__(&self, input: &PyTensor) -> PyResult<PyTensor> {
        self.forward(input)
    }
}

super::state::bind_state!(PyEmbedding);
