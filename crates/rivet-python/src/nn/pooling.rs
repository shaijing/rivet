use pyo3::prelude::*;
use rivet_nn::{Module, Pool2dOptions, StatefulModule};

use super::{spatial, state::bind_state};
use crate::{error::to_py_err, tensor::PyTensor};

macro_rules! pool_binding {
    ($binding:ident, $name:literal, $layer:ident, $signature:tt,
     ($($arg:ident: $type:ty),*), $constructor:block) => {
        #[pyclass(name = $name, module = "rivet.nn")]
        pub(super) struct $binding(pub(super) rivet_nn::$layer);

        #[pymethods]
        impl $binding {
            #[new]
            #[pyo3(signature = $signature)]
            fn new($($arg: $type),*) -> PyResult<Self> {
                let pool = $constructor?;
                Ok(Self(pool))
            }

            fn forward(&self, input: &PyTensor) -> PyResult<PyTensor> {
                self.0.forward(&input.inner).map(Into::into).map_err(to_py_err)
            }

            fn __call__(&self, input: &PyTensor) -> PyResult<PyTensor> {
                self.forward(input)
            }
        }

        bind_state!($binding);
    };
}

fn options(
    kernel_size: &Bound<'_, PyAny>,
    stride: Option<&Bound<'_, PyAny>>,
    padding: Option<&Bound<'_, PyAny>>,
    channels_last: bool,
) -> PyResult<Pool2dOptions> {
    let kernel_size = spatial::size(kernel_size)?;
    Ok(Pool2dOptions {
        kernel_size,
        stride: spatial::size_or(stride, kernel_size)?,
        padding: spatial::size_or(padding, [0; 2])?,
        layout: spatial::layout(channels_last),
    })
}

pool_binding!(
    PyMaxPool2d, "MaxPool2d", MaxPool2d,
    (kernel_size, *, stride=None, padding=None, channels_last=false),
    (kernel_size: &Bound<'_, PyAny>, stride: Option<&Bound<'_, PyAny>>,
     padding: Option<&Bound<'_, PyAny>>, channels_last: bool),
    { rivet_nn::MaxPool2d::new(options(kernel_size, stride, padding, channels_last)?).map_err(to_py_err) }
);
pool_binding!(
    PyAvgPool2d, "AvgPool2d", AvgPool2d,
    (kernel_size, *, stride=None, padding=None, count_include_pad=true, channels_last=false),
    (kernel_size: &Bound<'_, PyAny>, stride: Option<&Bound<'_, PyAny>>,
     padding: Option<&Bound<'_, PyAny>>, count_include_pad: bool, channels_last: bool),
    { rivet_nn::AvgPool2d::new(options(kernel_size, stride, padding, channels_last)?, count_include_pad).map_err(to_py_err) }
);

macro_rules! adaptive_pool_binding {
    ($binding:ident, $name:literal, $layer:ident) => {
        pool_binding!(
            $binding, $name, $layer,
            (output_size, *, channels_last=false),
            (output_size: &Bound<'_, PyAny>, channels_last: bool),
            { rivet_nn::$layer::new(spatial::size(output_size)?, spatial::layout(channels_last)).map_err(to_py_err) }
        );
    };
}

adaptive_pool_binding!(PyAdaptiveAvgPool2d, "AdaptiveAvgPool2d", AdaptiveAvgPool2d);
adaptive_pool_binding!(PyAdaptiveMaxPool2d, "AdaptiveMaxPool2d", AdaptiveMaxPool2d);

pub(super) fn register(nn: &Bound<'_, PyModule>) -> PyResult<()> {
    nn.add_class::<PyMaxPool2d>()?;
    nn.add_class::<PyAvgPool2d>()?;
    nn.add_class::<PyAdaptiveAvgPool2d>()?;
    nn.add_class::<PyAdaptiveMaxPool2d>()
}
