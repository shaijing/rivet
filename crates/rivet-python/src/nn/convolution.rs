use pyo3::prelude::*;
use rivet_nn::{ConvOptions, Module, StatefulModule};

use super::{spatial, state::bind_state};
use crate::{
    error::to_py_err,
    random::PyRandomKey,
    tensor::{PyTensor, device_from_name, dtype_from_name},
};

macro_rules! convolution {
    ($binding:ident, $name:literal, $layer:ident) => {
        #[pyclass(name = $name, module = "rivet.nn")]
        pub(super) struct $binding(pub(super) rivet_nn::$layer);

        #[pymethods]
        impl $binding {
            #[new]
            #[pyo3(signature = (in_channels, out_channels, kernel_size, key, *, stride=None, padding=None, dilation=None, groups=1, bias=true, output_padding=None, channels_last=false, dtype="float32", device="cpu"))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                in_channels: usize,
                out_channels: usize,
                kernel_size: &Bound<'_, PyAny>,
                key: &PyRandomKey,
                stride: Option<&Bound<'_, PyAny>>,
                padding: Option<&Bound<'_, PyAny>>,
                dilation: Option<&Bound<'_, PyAny>>,
                groups: usize,
                bias: bool,
                output_padding: Option<&Bound<'_, PyAny>>,
                channels_last: bool,
                dtype: &str,
                device: &str,
            ) -> PyResult<Self> {
                let options = ConvOptions {
                    stride: spatial::size_or(stride, [1; _])?,
                    padding: spatial::size_or(padding, [0; _])?,
                    dilation: spatial::size_or(dilation, [1; _])?,
                    groups,
                    output_padding: spatial::size_or(output_padding, [0; _])?,
                    layout: spatial::layout(channels_last),
                };
                rivet_nn::$layer::new(
                    in_channels, out_channels, spatial::size(kernel_size)?, options, bias,
                    dtype_from_name(dtype)?, &device_from_name(device)?, key.0,
                ).map(Self).map_err(to_py_err)
            }

            #[getter]
            fn weight(&self) -> PyTensor {
                self.0.weight.clone().into()
            }

            #[setter]
            fn set_weight(&mut self, weight: &PyTensor) {
                self.0.weight = weight.inner.clone();
            }

            #[getter]
            fn bias(&self) -> Option<PyTensor> {
                self.0.bias.clone().map(Into::into)
            }

            #[setter]
            fn set_bias(&mut self, bias: Option<&PyTensor>) {
                self.0.bias = bias.map(|bias| bias.inner.clone());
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

convolution!(PyConv1d, "Conv1d", Conv1d);
convolution!(PyConv2d, "Conv2d", Conv2d);
convolution!(PyConv3d, "Conv3d", Conv3d);
convolution!(PyConvTranspose1d, "ConvTranspose1d", ConvTranspose1d);
convolution!(PyConvTranspose2d, "ConvTranspose2d", ConvTranspose2d);
convolution!(PyConvTranspose3d, "ConvTranspose3d", ConvTranspose3d);

pub(super) fn register(nn: &Bound<'_, PyModule>) -> PyResult<()> {
    nn.add_class::<PyConv1d>()?;
    nn.add_class::<PyConv2d>()?;
    nn.add_class::<PyConv3d>()?;
    nn.add_class::<PyConvTranspose1d>()?;
    nn.add_class::<PyConvTranspose2d>()?;
    nn.add_class::<PyConvTranspose3d>()
}
