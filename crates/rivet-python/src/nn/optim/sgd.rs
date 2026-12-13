use pyo3::{exceptions::PyTypeError, prelude::*};
use rivet_nn::{StatefulModule, optim::SgdConfig};

use crate::error::to_py_err;

use super::super::{
    container::{PyResidual, PySequential},
    convolution::{
        PyConv1d, PyConv2d, PyConv3d, PyConvTranspose1d, PyConvTranspose2d, PyConvTranspose3d,
    },
    dropout::PyDropout,
    embedding::PyEmbedding,
    linear::PyLinear,
    normalization::{PyBatchNorm2d, PyLayerNorm},
    pooling::{PyAdaptiveAvgPool2d, PyAdaptiveMaxPool2d, PyAvgPool2d, PyMaxPool2d},
    reshape::PyFlatten,
};

#[pyclass(name = "SGD", module = "rivet.nn.optim")]
pub(super) struct PySgd(pub(super) rivet_nn::optim::Sgd);

#[pymethods]
impl PySgd {
    #[new]
    #[pyo3(signature = (lr, *, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=false))]
    fn new(
        lr: f64,
        momentum: f64,
        dampening: f64,
        weight_decay: f64,
        nesterov: bool,
    ) -> PyResult<Self> {
        let config = SgdConfig {
            momentum,
            dampening,
            weight_decay,
            nesterov,
        };
        rivet_nn::optim::Sgd::new(lr, config)
            .map(Self)
            .map_err(to_py_err)
    }

    #[getter]
    fn lr(&self) -> f64 {
        self.0.lr()
    }

    #[setter]
    fn set_lr(&mut self, lr: f64) -> PyResult<()> {
        self.0.set_lr(lr).map_err(to_py_err)
    }

    /// Replace the model's updated leaves and return the number updated.
    fn step(&mut self, model: &Bound<'_, PyAny>) -> PyResult<usize> {
        with_model(model, |model| self.0.step(model).map_err(to_py_err))
    }

    fn zero_grad(&self, model: &Bound<'_, PyAny>) -> PyResult<()> {
        with_model(model, |model| self.0.zero_grad(model).map_err(to_py_err))
    }
}

fn with_model<T>(
    model: &Bound<'_, PyAny>,
    run: impl FnOnce(&mut dyn StatefulModule) -> PyResult<T>,
) -> PyResult<T> {
    // Check the class before borrowing so an existing borrow reports its error.
    macro_rules! dispatch_classes {
        ($($layer:ty),* $(,)?) => {
            $(
                if let Ok(layer) = model.cast::<$layer>() {
                    return run(&mut layer.try_borrow_mut()?.0);
                }
            )*
        };
    }
    dispatch_classes!(
        PySequential,
        PyResidual,
        PyLinear,
        PyEmbedding,
        PyLayerNorm,
        PyBatchNorm2d,
        PyConv1d,
        PyConv2d,
        PyConv3d,
        PyConvTranspose1d,
        PyConvTranspose2d,
        PyConvTranspose3d,
        PyDropout,
        PyFlatten,
        PyAvgPool2d,
        PyMaxPool2d,
        PyAdaptiveAvgPool2d,
        PyAdaptiveMaxPool2d,
    );
    Err(PyTypeError::new_err("expected a stateful rivet.nn module"))
}
