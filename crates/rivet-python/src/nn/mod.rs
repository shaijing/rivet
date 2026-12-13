use pyo3::prelude::*;

mod activation;
mod container;
mod convolution;
mod dropout;
mod embedding;
mod linear;
mod loss;
mod normalization;
mod optim;
mod pooling;
mod reshape;
mod resnet;
mod spatial;
mod state;

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let nn = PyModule::new(m.py(), "_nn")?;
    nn.add_class::<linear::PyLinear>()?;
    nn.add_class::<embedding::PyEmbedding>()?;
    nn.add_class::<normalization::PyLayerNorm>()?;
    nn.add_class::<activation::PyActivation>()?;
    nn.add_class::<dropout::PyDropout>()?;
    nn.add_class::<container::PySequential>()?;
    nn.add_function(wrap_pyfunction!(linear::linear, &nn)?)?;
    nn.add_function(wrap_pyfunction!(loss::mse_loss, &nn)?)?;
    nn.add_function(wrap_pyfunction!(loss::cross_entropy, &nn)?)?;
    convolution::register(&nn)?;
    pooling::register(&nn)?;
    nn.add_class::<normalization::PyBatchNorm2d>()?;
    nn.add_class::<reshape::PyFlatten>()?;
    nn.add_class::<container::PyResidual>()?;
    nn.add_function(wrap_pyfunction!(loss::l1_loss, &nn)?)?;
    nn.add_function(wrap_pyfunction!(resnet::resnet18, &nn)?)?;
    optim::register(&nn)?;
    m.add_submodule(&nn)
}
