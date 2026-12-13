use super::convolution::{
    PyConv1d, PyConv2d, PyConv3d, PyConvTranspose1d, PyConvTranspose2d, PyConvTranspose3d,
};
use super::pooling::{PyAdaptiveAvgPool2d, PyAdaptiveMaxPool2d, PyAvgPool2d, PyMaxPool2d};
use super::{
    activation::PyActivation, dropout::PyDropout, embedding::PyEmbedding, linear::PyLinear,
    normalization::PyLayerNorm,
};
use super::{normalization::PyBatchNorm2d, reshape::PyFlatten, state::bind_state};
use crate::{error::to_py_err, random::PyRandomKey, tensor::PyTensor};
use pyo3::{exceptions::PyTypeError, prelude::*};
use rivet_nn::ModuleT;
use rivet_nn::StatefulModule;

#[pyclass(name = "Sequential", module = "rivet.nn")]
pub(super) struct PySequential(pub(super) rivet_nn::Sequential);

#[pymethods]
impl PySequential {
    #[new]
    fn new() -> Self {
        Self(rivet_nn::Sequential::new())
    }

    /// Add a copy of a layer to this container.
    fn add(&mut self, name: String, layer: &Bound<'_, PyAny>) -> PyResult<()> {
        let result = if let Ok(layer) = layer.extract::<PyRef<'_, PyLinear>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyEmbedding>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyLayerNorm>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyDropout>>() {
            self.0.add(name, layer.0)
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyConv1d>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyConv2d>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyConv3d>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyConvTranspose1d>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyConvTranspose2d>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyConvTranspose3d>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyMaxPool2d>>() {
            self.0.add(name, layer.0)
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyAvgPool2d>>() {
            self.0.add(name, layer.0)
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyAdaptiveAvgPool2d>>() {
            self.0.add(name, layer.0)
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyAdaptiveMaxPool2d>>() {
            self.0.add(name, layer.0)
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyBatchNorm2d>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyFlatten>>() {
            self.0.add(name, layer.0)
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyResidual>>() {
            self.0.add(name, layer.0.clone())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PyActivation>>() {
            self.0.add_activation(name, layer.native())
        } else if let Ok(layer) = layer.extract::<PyRef<'_, PySequential>>() {
            self.0.add(name, layer.0.clone())
        } else {
            return Err(PyTypeError::new_err(
                "expected a rivet.nn layer or another Sequential",
            ));
        };
        result.map_err(to_py_err)
    }

    fn register_buffer(&mut self, name: String, value: &PyTensor) -> PyResult<()> {
        self.0
            .register_buffer(name, &value.inner)
            .map_err(to_py_err)
    }

    fn forward(&self, input: &PyTensor, key: &PyRandomKey) -> PyResult<PyTensor> {
        self.0
            .forward(&input.inner, key.0)
            .map(Into::into)
            .map_err(to_py_err)
    }

    fn forward_t(&self, input: &PyTensor, training: bool, key: &PyRandomKey) -> PyResult<PyTensor> {
        self.0
            .forward_t(&input.inner, training, key.0)
            .map(Into::into)
            .map_err(to_py_err)
    }

    fn __call__(&self, input: &PyTensor, key: &PyRandomKey) -> PyResult<PyTensor> {
        self.forward(input, key)
    }
}

super::state::bind_state!(PySequential);

#[pyclass(name = "Residual", module = "rivet.nn")]
pub(super) struct PyResidual(pub(super) rivet_nn::Residual);

#[pymethods]
impl PyResidual {
    #[new]
    #[pyo3(signature = (branch, shortcut=None))]
    fn new(branch: &PySequential, shortcut: Option<&PySequential>) -> PyResult<Self> {
        rivet_nn::Residual::new(branch.0.clone(), shortcut.map(|layer| layer.0.clone()))
            .map(Self)
            .map_err(to_py_err)
    }

    fn forward(&self, input: &PyTensor, key: &PyRandomKey) -> PyResult<PyTensor> {
        self.0
            .forward(&input.inner, key.0)
            .map(Into::into)
            .map_err(to_py_err)
    }

    fn forward_t(&self, input: &PyTensor, training: bool, key: &PyRandomKey) -> PyResult<PyTensor> {
        self.0
            .forward_t(&input.inner, training, key.0)
            .map(Into::into)
            .map_err(to_py_err)
    }

    fn __call__(&self, input: &PyTensor, key: &PyRandomKey) -> PyResult<PyTensor> {
        self.forward(input, key)
    }
}

bind_state!(PyResidual);
