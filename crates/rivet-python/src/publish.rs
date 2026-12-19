use std::path::PathBuf;

use pyo3::prelude::*;

use rivet_data::dataset::publish::{self, HubPublishOptions, HubSharding, S3PublishOptions};

use crate::dataset::extract_data_files;
use crate::error::to_py_err;

/// Prepare local tabular files or an image folder as Hugging Face-compatible Parquet splits.
#[pyfunction]
#[pyo3(signature = (source, output, *, data_files=None, num_shards=None, max_shard_size=None))]
pub(crate) fn prepare_hub_dataset(
    py: Python<'_>,
    source: PathBuf,
    output: PathBuf,
    data_files: Option<Bound<'_, PyAny>>,
    num_shards: Option<usize>,
    max_shard_size: Option<usize>,
) -> PyResult<Vec<PathBuf>> {
    let data_files = data_files.as_ref().map(extract_data_files).transpose()?;
    let sharding = HubSharding::from_limits(num_shards, max_shard_size).map_err(to_py_err)?;
    py.detach(move || {
        publish::prepare_hub_dataset_with_sharding(source, output, data_files.as_ref(), sharding)
    })
    .map_err(to_py_err)
}

/// Prepare and publish a local dataset to the Hugging Face Hub in one commit.
#[pyfunction]
#[pyo3(signature = (source, repo_id, *, private=true, data_files=None, commit_message=None, num_shards=None, max_shard_size=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_to_hub(
    py: Python<'_>,
    source: PathBuf,
    repo_id: String,
    private: bool,
    data_files: Option<Bound<'_, PyAny>>,
    commit_message: Option<String>,
    num_shards: Option<usize>,
    max_shard_size: Option<usize>,
) -> PyResult<String> {
    let mut options = HubPublishOptions {
        private,
        data_files: data_files.as_ref().map(extract_data_files).transpose()?,
        sharding: HubSharding::from_limits(num_shards, max_shard_size).map_err(to_py_err)?,
        ..Default::default()
    };
    if let Some(message) = commit_message {
        options.commit_message = message;
    }
    py.detach(move || publish::push_to_hub(source, &repo_id, &options))
        .map_err(to_py_err)
}

/// Upload a local file or directory to an S3 prefix and return the relative object keys.
#[pyfunction]
#[pyo3(signature = (source, destination, *, overwrite=false))]
pub(crate) fn upload_dataset(
    py: Python<'_>,
    source: PathBuf,
    destination: String,
    overwrite: bool,
) -> PyResult<Vec<String>> {
    py.detach(move || publish::upload_dataset(source, &destination, overwrite))
        .map_err(to_py_err)
}

/// Prepare local data as Parquet shards and upload it to an S3 prefix.
#[pyfunction]
#[pyo3(signature = (source, destination, *, overwrite=false, data_files=None, num_shards=None, max_shard_size=None))]
pub(crate) fn publish_to_s3(
    py: Python<'_>,
    source: PathBuf,
    destination: String,
    overwrite: bool,
    data_files: Option<Bound<'_, PyAny>>,
    num_shards: Option<usize>,
    max_shard_size: Option<usize>,
) -> PyResult<Vec<String>> {
    let options = S3PublishOptions {
        overwrite,
        data_files: data_files.as_ref().map(extract_data_files).transpose()?,
        sharding: HubSharding::from_limits(num_shards, max_shard_size).map_err(to_py_err)?,
    };
    py.detach(move || publish::publish_to_s3(source, &destination, &options))
        .map_err(to_py_err)
}
