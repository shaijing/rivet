#![deny(clippy::unwrap_used)]

use pyo3::prelude::*;

mod cuda;
mod dataset;
mod dlpack;
mod download;
mod dtype;
mod error;
mod linalg;
mod loader;
mod numpy;
mod pipeline;
mod publish;
mod random;
mod spectrogram;
mod structured;
mod tensor;
mod text;
mod volume;

#[cfg(feature = "bench-internals")]
#[pyfunction]
fn _bench_set_matmul_kernel(kernel: &str) -> PyResult<()> {
    use rivet_core::bench::{MatmulKernel, set_matmul_kernel};
    set_matmul_kernel(match kernel {
        "default" => MatmulKernel::Default,
        "blas" => MatmulKernel::Blas,
        "scalar" => MatmulKernel::Scalar,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "unknown matmul kernel",
            ));
        }
    });
    Ok(())
}

#[pymodule]
fn _rivet(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "bench-internals")]
    m.add_function(wrap_pyfunction!(_bench_set_matmul_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(cuda::cuda_device_count, m)?)?;
    // Configure the shared runtime before Python workers can submit BLAS calls.
    rivet_core::openblas_info();
    text::register(m)?;
    linalg::register(m)?;
    m.add_class::<dlpack::PyDLPackTensor>()?;
    m.add_class::<tensor::PyTensor>()?;
    m.add_class::<tensor::PyHostBuffer>()?;
    m.add_class::<tensor::buffer::PyBufferRef>()?;
    m.add_class::<tensor::buffer::PyBufferMut>()?;
    tensor::ad::register(m)?;
    tensor::ir::register(m)?;
    m.add_class::<tensor::PyExclusiveTensor>()?;
    m.add_class::<tensor::PyPrimitive>()?;
    m.add_class::<tensor::PyTransformFrame>()?;
    m.add_class::<tensor::PyTransformContext>()?;
    m.add_class::<random::PyGenerator>()?;
    m.add_class::<random::PyRandomContext>()?;
    m.add_function(wrap_pyfunction!(tensor::tensor_allocator, m)?)?;
    m.add_class::<dataset::PyArrowDataset>()?;
    m.add_class::<dataset::PyDataset>()?;
    m.add_class::<dataset::PyDatasetDict>()?;
    m.add_class::<dataset::PyImageFolderDataset>()?;
    m.add_class::<loader::PyDataLoader>()?;
    m.add_class::<pipeline::PyTransform>()?;
    m.add_class::<pipeline::PyImagePipeline>()?;
    m.add_class::<structured::PyAnnotatedSample>()?;
    m.add_class::<structured::PyStructuredPipeline>()?;
    m.add_class::<structured::PyStructuredLoader>()?;
    m.add_class::<structured::PyVideoSample>()?;
    m.add_class::<volume::PyVolumeSample>()?;
    m.add_class::<spectrogram::PySpectrogramSample>()?;
    m.add_function(wrap_pyfunction!(structured::mix_batch, m)?)?;
    m.add_function(wrap_pyfunction!(structured::pad_image_batch, m)?)?;
    m.add_function(wrap_pyfunction!(structured::temporal_subsample, m)?)?;
    m.add_function(wrap_pyfunction!(loader::read_image_batch, m)?)?;
    m.add_function(wrap_pyfunction!(dataset::load_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(dataset::_convert_torch_images, m)?)?;
    m.add_function(wrap_pyfunction!(dataset::_list_datasets, m)?)?;
    m.add_function(wrap_pyfunction!(download::download_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(publish::upload_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(publish::prepare_hub_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(publish::push_to_hub, m)?)?;
    m.add_function(wrap_pyfunction!(publish::publish_to_s3, m)?)?;
    m.add_function(wrap_pyfunction!(download::_run_cli, m)?)?;
    m.add_function(wrap_pyfunction!(download::delete_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(download::_dataset_cache, m)?)?;
    Ok(())
}
