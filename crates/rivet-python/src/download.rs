use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use pyo3::exceptions::{PyFileNotFoundError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyMapping, PyString};
use rivet_data::dataset::{
    self, DataFiles, DownloadFormat, DownloadOptions, HubPublishOptions, HubSharding,
    PreparedFormat, TorchDatasetProvider,
};
use rivet_data::{DataError, DataResult};
use rivet_vision::VisionError;

use crate::error::to_py_err;

struct Torchvision {
    error: RefCell<Option<PyErr>>,
}

impl Torchvision {
    fn call(
        &self,
        function: &str,
        location: &str,
        root: &Path,
        output: Option<(&Path, PreparedFormat)>,
    ) -> DataResult<()> {
        Python::attach(|py| {
            let module = py.import("rivet._torch_dataset")?;
            match output {
                Some((output, format)) => {
                    module.call_method1(function, (location, root, output, format.as_str()))?
                }
                None => module.call_method1(function, (location, root))?,
            };
            Ok(())
        })
        .map_err(|err| {
            self.error.replace(Some(err));
            DataError::Io(std::io::Error::other(
                "torchvision dataset operation failed",
            ))
        })
    }
}

impl TorchDatasetProvider for Torchvision {
    fn download(&self, location: &str, destination: &Path) -> DataResult<()> {
        self.call("_download_torch", location, destination, None)
    }

    fn convert(&self, location: &str, root: &Path, destination: &Path) -> DataResult<()> {
        self.convert_prepared(location, root, destination, PreparedFormat::Lance)
    }

    fn convert_arrow(&self, location: &str, root: &Path, destination: &Path) -> DataResult<()> {
        self.convert_prepared(location, root, destination, PreparedFormat::ArrowIpcFile)
    }

    fn convert_prepared(
        &self,
        location: &str,
        root: &Path,
        destination: &Path,
        format: PreparedFormat,
    ) -> DataResult<()> {
        self.call(
            "_convert_torch",
            location,
            root,
            Some((destination, format)),
        )
    }
}

/// Return the local path to a downloaded dataset or prepared bundle.
///
/// Set offline=True to reuse only completed cache entries and extract=False
/// to keep HTTP archives. Use data_files and json_columns with a prepared format.
#[pyfunction]
#[pyo3(signature = (source, *, revision=None, cache_dir=None, offline=false, extract=true, format="raw", data_files=None, json_columns=None, refresh=false, sha256=None, verify=false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn download_dataset(
    py: Python<'_>,
    source: String,
    revision: Option<String>,
    cache_dir: Option<PathBuf>,
    offline: bool,
    extract: bool,
    format: &str,
    data_files: Option<Bound<'_, PyAny>>,
    json_columns: Option<Bound<'_, PyAny>>,
    refresh: bool,
    sha256: Option<String>,
    verify: bool,
) -> PyResult<PathBuf> {
    let format = format.parse::<DownloadFormat>().map_err(to_py_err)?;
    if format == DownloadFormat::Raw && (data_files.is_some() || json_columns.is_some()) {
        return Err(PyValueError::new_err(
            "data_files and json_columns require a prepared format",
        ));
    }
    let data_files = data_files.as_ref().map(extract_data_files).transpose()?;
    let json_columns = json_columns
        .as_ref()
        .map(|columns| {
            if columns.is_instance_of::<PyString>() {
                return Err(PyValueError::new_err(
                    "json_columns must contain unique, nonempty column names",
                ));
            }
            columns.extract::<Vec<String>>().map_err(|_| {
                PyValueError::new_err("json_columns must contain unique, nonempty column names")
            })
        })
        .transpose()?;
    let cache_dir = expand_cache_dir(py, cache_dir)?;
    let options = DownloadOptions {
        revision,
        cache_dir,
        offline,
        refresh,
        sha256,
        verify,
        keep_archive: !extract,
        format,
        data_files,
        json_columns,
    };
    with_torchvision(py, move |provider| {
        Ok(dataset::download_dataset_with_torch(
            &source,
            &options,
            Some(provider),
        )?)
    })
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
    py.detach(move || dataset::upload_dataset(source, &destination, overwrite))
        .map_err(to_py_err)
}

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
        dataset::prepare_hub_dataset_with_sharding(source, output, data_files.as_ref(), sharding)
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
    py.detach(move || dataset::push_to_hub(source, &repo_id, &options))
        .map_err(to_py_err)
}

pub(crate) fn expand_cache_dir(
    py: Python<'_>,
    cache_dir: Option<PathBuf>,
) -> PyResult<Option<PathBuf>> {
    cache_dir
        .map(|path| -> PyResult<PathBuf> {
            if path.to_string_lossy().starts_with('~') {
                py.import("pathlib")?
                    .getattr("Path")?
                    .call1((path,))?
                    .call_method0("expanduser")?
                    .extract()
            } else {
                Ok(path)
            }
        })
        .transpose()
}

pub(crate) fn with_torchvision<T: Send>(
    py: Python<'_>,
    operation: impl FnOnce(&dyn TorchDatasetProvider) -> Result<T, VisionError> + Send,
) -> PyResult<T> {
    py.detach(move || {
        let provider = Torchvision {
            error: RefCell::new(None),
        };
        operation(&provider).map_err(|err| {
            provider.error.into_inner().unwrap_or_else(|| match err {
                VisionError::Data(DataError::Io(err)) if err.kind() == ErrorKind::NotFound => {
                    PyFileNotFoundError::new_err(err.to_string())
                }
                err => to_py_err(err),
            })
        })
    })
}

pub(crate) fn extract_data_files(value: &Bound<'_, PyAny>) -> PyResult<DataFiles> {
    if value.is_instance_of::<PyString>() {
        return Ok(DataFiles::File(value.extract()?));
    }
    let mapping = value
        .cast::<PyMapping>()
        .map_err(|_| PyTypeError::new_err("data_files must be a string or a mapping of splits"))?;
    let mut splits = BTreeMap::new();
    for item in mapping.items()?.try_iter()? {
        let (split, patterns): (String, Bound<'_, PyAny>) = item?.extract()?;
        let patterns = if patterns.is_instance_of::<PyString>() {
            vec![patterns.extract()?]
        } else {
            patterns.extract()?
        };
        splits.insert(split, patterns);
    }
    Ok(DataFiles::Splits(splits))
}

#[pyfunction]
pub(crate) fn _dataset_cache() -> PyResult<PathBuf> {
    dataset::dataset_cache_dir().map_err(to_py_err)
}

/// Delete cached entries for an exact dataset name and return the number removed.
#[pyfunction]
#[pyo3(signature = (name, *, cache_dir=None, format=None))]
pub(crate) fn delete_dataset(
    py: Python<'_>,
    name: String,
    cache_dir: Option<PathBuf>,
    format: Option<&str>,
) -> PyResult<usize> {
    let format = format
        .map(str::parse::<PreparedFormat>)
        .transpose()
        .map_err(to_py_err)?;
    let root = match expand_cache_dir(py, cache_dir)? {
        Some(root) => root,
        None => dataset::dataset_cache_dir().map_err(to_py_err)?,
    };
    py.detach(move || dataset::delete_dataset(root, &name, format))
        .map_err(|err| match err {
            DataError::Io(err) if err.kind() == ErrorKind::NotFound => {
                PyFileNotFoundError::new_err(err.to_string())
            }
            err => to_py_err(err),
        })
}

#[pyfunction]
pub(crate) fn _run_cli(
    py: Python<'_>,
    args: Vec<String>,
    stdout_terminal: bool,
    stderr_terminal: bool,
) -> PyResult<(i32, String, String)> {
    let cli = match rivet_cli::Cli::from_args(
        args.into_iter().map(Into::into),
        stdout_terminal,
        stderr_terminal,
    ) {
        Ok(cli) => cli,
        Err((0, output)) => return Ok((0, output, String::new())),
        Err((status, error)) => return Ok((status, String::new(), error)),
    };
    let (result, python_error) = py.detach(|| {
        let provider = Torchvision {
            error: RefCell::new(None),
        };
        let result = cli.run(Some(&provider), stdout_terminal);
        (result, provider.error.into_inner())
    });
    if let Some(error) = python_error {
        if error.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) {
            return Err(error);
        }
        return Ok((1, String::new(), cli.diagnostic(error, stderr_terminal)));
    }
    Ok(match result {
        Ok(output) => (0, output, String::new()),
        Err(error) => (1, String::new(), cli.diagnostic(error, stderr_terminal)),
    })
}
