use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::error::ArrowError;
use arrow::record_batch::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use http::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use reqwest::StatusCode;
use reqwest::blocking::{RequestBuilder, Response};
use serde::Deserialize;
use serde_json::json;
use xet::xet_session::{Sha256Policy, XetSessionBuilder};

use super::publish_image_folder::ImageFolder;
use super::{DataFiles, parse_url, remote, tabular};
use crate::dataset::prepare::{align_batch, merged_schema, open_file};
use crate::errors::{DataResult, invalid_argument};

const MAX_SHARDS: usize = 99_999;
const DEFAULT_SHARD_SIZE: usize = 500_000_000;

/// How rows are distributed into contiguous Parquet shards of each split.
#[derive(Debug, Clone, Copy)]
pub enum HubSharding {
    Single,
    NumShards(usize),
    /// Target size in estimated uncompressed Arrow bytes.
    MaxShardSize(usize),
}

impl Default for HubSharding {
    fn default() -> Self {
        Self::MaxShardSize(DEFAULT_SHARD_SIZE)
    }
}

impl HubSharding {
    pub fn from_limits(
        num_shards: Option<usize>,
        max_shard_size: Option<usize>,
    ) -> DataResult<Self> {
        match (num_shards, max_shard_size) {
            (None, None) => Ok(Self::default()),
            (Some(count), None) => Ok(Self::NumShards(count)),
            (None, Some(bytes)) => Ok(Self::MaxShardSize(bytes)),
            (Some(_), Some(_)) => Err(invalid_argument(
                "num_shards and max_shard_size are mutually exclusive",
            )),
        }
    }

    fn validate(self) -> DataResult<()> {
        match self {
            Self::NumShards(count) if !(1..=MAX_SHARDS).contains(&count) => Err(invalid_argument(
                format!("num_shards must be between 1 and {MAX_SHARDS}"),
            )),
            Self::MaxShardSize(0) => Err(invalid_argument("max_shard_size must be positive")),
            _ => Ok(()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HubPublishOptions {
    /// Visibility of a new repository and required visibility of an existing one.
    pub private: bool,
    pub data_files: Option<DataFiles>,
    pub commit_message: String,
    pub sharding: HubSharding,
}

impl Default for HubPublishOptions {
    fn default() -> Self {
        Self {
            private: true,
            data_files: None,
            commit_message: "Upload dataset with Rivet".into(),
            sharding: HubSharding::default(),
        }
    }
}

/// Prepare local tabular files or an image folder as Hub-compatible Parquet splits.
/// The output directory must not already exist.
pub fn prepare_hub_dataset(
    source: impl AsRef<Path>,
    output: impl AsRef<Path>,
    data_files: Option<&DataFiles>,
) -> DataResult<Vec<PathBuf>> {
    prepare_hub_dataset_with_sharding(source, output, data_files, HubSharding::default())
}

/// Prepare a local dataset using the requested Parquet sharding.
pub fn prepare_hub_dataset_with_sharding(
    source: impl AsRef<Path>,
    output: impl AsRef<Path>,
    data_files: Option<&DataFiles>,
    sharding: HubSharding,
) -> DataResult<Vec<PathBuf>> {
    let output = std::path::absolute(output)?;
    let parent = output
        .parent()
        .ok_or_else(|| invalid_argument("expected an output directory"))?;
    let staging = tempfile::tempdir_in(parent)?;
    let keys = prepare_splits(source.as_ref(), staging.path(), data_files, sharding)?;
    fs::create_dir(&output)?;
    if let Err(error) = fs::rename(staging.path().join("data"), output.join("data")) {
        let _ = fs::remove_dir(&output);
        return Err(error.into());
    }
    Ok(keys.into_iter().map(|key| output.join(key)).collect())
}

fn prepare_splits(
    source: &Path,
    output: &Path,
    data_files: Option<&DataFiles>,
    sharding: HubSharding,
) -> DataResult<Vec<String>> {
    sharding.validate()?;
    let source = source.canonicalize()?;
    let base = if source.is_dir() {
        source.as_path()
    } else {
        source.parent().expect("canonical file path has a parent")
    };
    let groups = tabular::select_files_if_present(&source, base, data_files, Some(output))?;
    fs::create_dir(output.join("data"))?;
    let Some(groups) = groups else {
        let images = ImageFolder::discover(&source)?;
        let mut keys = Vec::new();
        for (split, images_split) in images.splits {
            let bytes = if matches!(sharding, HubSharding::MaxShardSize(_)) {
                images_split.estimated_bytes()?
            } else {
                0
            };
            let plan = (
                plan_shards(images_split.len(), bytes, sharding)?,
                Some(images_split.len()),
            );
            keys.extend(write_parquet_shards(
                output,
                &split,
                &images.schema,
                images_split.batches(images.schema.clone()),
                plan,
            )?);
        }
        return Ok(keys);
    };
    if groups.is_empty() {
        return Err(invalid_argument("at least one split is required"));
    }
    let mut keys = Vec::with_capacity(groups.len());
    for (split, paths) in groups {
        if split.is_empty()
            || !split
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(invalid_argument(format!(
                "invalid Hub split name: {split:?}"
            )));
        }
        let plan = shard_plan(&paths, sharding)?;
        let readers = paths
            .iter()
            .map(|path| open_hub_input(path))
            .collect::<DataResult<Vec<_>>>()?;
        let schema = merged_schema(readers.iter().map(|reader| reader.schema()))?;
        let batches = readers
            .into_iter()
            .flatten()
            .map(|batch| align_batch(batch?, &schema));
        keys.extend(write_parquet_shards(
            output, &split, &schema, batches, plan,
        )?);
    }
    Ok(keys)
}

fn write_parquet_shards(
    output: &Path,
    split: &str,
    schema: &arrow::datatypes::SchemaRef,
    mut batches: impl Iterator<Item = Result<RecordBatch, ArrowError>>,
    (shards, rows): (usize, Option<usize>),
) -> DataResult<Vec<String>> {
    let metadata = schema
        .metadata()
        .get("huggingface")
        .map(|value| vec![KeyValue::new("huggingface".into(), value.clone())]);
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .set_max_row_group_row_count(Some(4096))
        .set_max_row_group_bytes(Some(100_000_000))
        .set_key_value_metadata(metadata)
        .build();
    let mut keys = Vec::with_capacity(shards);
    let mut pending: Option<RecordBatch> = None;
    for index in 0..shards {
        let key = format!("data/{split}-{index:05}-of-{shards:05}.parquet");
        let file = BufWriter::new(File::create(output.join(&key))?);
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(properties.clone()))
            .map_err(io::Error::other)?;
        let mut remaining = rows.map(|rows| rows / shards + usize::from(index < rows % shards));
        while remaining != Some(0) {
            let batch = match pending.take() {
                Some(batch) => batch,
                None => match batches.next() {
                    Some(batch) => batch?,
                    None if remaining.is_none() => break,
                    None => return Err(shard_row_count_changed()),
                },
            };
            let count = remaining.unwrap_or(batch.num_rows()).min(batch.num_rows());
            if count < batch.num_rows() {
                pending = Some(batch.slice(count, batch.num_rows() - count));
                writer
                    .write(&batch.slice(0, count))
                    .map_err(io::Error::other)?;
            } else {
                writer.write(&batch).map_err(io::Error::other)?;
            }
            remaining = remaining.map(|rows| rows - count);
        }
        writer.close().map_err(io::Error::other)?;
        keys.push(key);
    }
    if rows.is_some() {
        if pending.is_some() {
            return Err(shard_row_count_changed());
        }
        for batch in batches {
            if batch?.num_rows() != 0 {
                return Err(shard_row_count_changed());
            }
        }
    }
    Ok(keys)
}

fn shard_plan(paths: &[PathBuf], sharding: HubSharding) -> DataResult<(usize, Option<usize>)> {
    if matches!(sharding, HubSharding::Single | HubSharding::NumShards(1)) {
        return Ok((1, None));
    }
    let mut rows = 0usize;
    let mut bytes = 0usize;
    for path in paths {
        for batch in open_hub_input(path)? {
            let batch = batch?;
            rows = rows
                .checked_add(batch.num_rows())
                .ok_or_else(|| invalid_argument("split row count exceeds usize"))?;
            if matches!(sharding, HubSharding::MaxShardSize(_)) {
                for column in batch.columns() {
                    let size = match column.to_data().get_slice_memory_size() {
                        Ok(size) => size,
                        Err(ArrowError::NotYetImplemented(_)) => column.get_buffer_memory_size(),
                        Err(error) => return Err(error.into()),
                    };
                    bytes = bytes.saturating_add(size);
                }
            }
        }
    }
    Ok((plan_shards(rows, bytes, sharding)?, Some(rows)))
}

fn plan_shards(rows: usize, bytes: usize, sharding: HubSharding) -> DataResult<usize> {
    let shards = match sharding {
        HubSharding::NumShards(count) => count,
        // Match datasets' floor(bytes / target) + 1, including exact multiples.
        HubSharding::MaxShardSize(size) => (bytes / size).saturating_add(1).min(rows.max(1)),
        HubSharding::Single => 1,
    };
    if shards > rows.max(1) {
        return Err(invalid_argument(
            "num_shards cannot exceed the number of rows in a split",
        ));
    }
    HubSharding::NumShards(shards).validate()?;
    Ok(shards)
}

fn shard_row_count_changed() -> crate::errors::DataError {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "split row count changed while preparing Parquet shards",
    )
    .into()
}

fn open_hub_input(path: &Path) -> DataResult<Box<dyn RecordBatchReader + Send>> {
    if !path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("parquet"))
    {
        return open_file(path, None);
    }
    let reader =
        ParquetRecordBatchReaderBuilder::try_new(File::open(path)?).map_err(io::Error::other)?;
    let mut metadata = reader.schema().metadata().clone();
    if let Some(value) = reader
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .into_iter()
        .flatten()
        .find(|entry| entry.key == "huggingface")
        .and_then(|entry| entry.value.as_ref())
    {
        metadata.insert("huggingface".into(), value.clone());
    }
    let schema = Arc::new(reader.schema().as_ref().clone().with_metadata(metadata));
    let reader = reader
        .with_batch_size(4096)
        .build()
        .map_err(io::Error::other)?;
    Ok(Box::new(RecordBatchIterator::new(reader, schema)))
}

#[derive(Deserialize)]
struct RepoInfo {
    private: bool,
    sha: String,
    #[serde(default)]
    siblings: Vec<RepoFile>,
}

#[derive(Deserialize)]
struct RepoFile {
    rfilename: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CommitResponse {
    commit_url: String,
}

/// Prepare and publish Parquet splits on the Hub's main branch in one commit.
/// A missing repository is created using the requested visibility.
pub fn push_to_hub(
    source: impl AsRef<Path>,
    repo_id: &str,
    options: &HubPublishOptions,
) -> DataResult<String> {
    let (namespace, name) = repo_id
        .split_once('/')
        .filter(|(namespace, name)| {
            [namespace, name].into_iter().all(|part| {
                !part.is_empty()
                    && !matches!(*part, "." | "..")
                    && part
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
            })
        })
        .ok_or_else(|| {
            invalid_argument("expected a Hub dataset repository ID as namespace/name")
        })?;
    if options.commit_message.trim().is_empty() {
        return Err(invalid_argument("commit_message must not be empty"));
    }
    let endpoint = parse_url(
        &std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into()),
    )?;
    if !matches!(endpoint.scheme(), "http" | "https")
        || endpoint.host().is_none()
        || !endpoint.username().is_empty()
        || endpoint.password().is_some()
        || endpoint.query().is_some()
        || endpoint.fragment().is_some()
    {
        return Err(invalid_argument("invalid Hugging Face endpoint"));
    }
    let token = remote::hf_token()
        .ok_or_else(|| invalid_argument("a Hugging Face write token is required"))?;
    let staging = tempfile::tempdir()?;
    let keys = prepare_splits(
        source.as_ref(),
        staging.path(),
        options.data_files.as_ref(),
        options.sharding,
    )?;
    let client = remote::client()?;
    let repo_url = remote::at(
        &endpoint,
        &["api", "datasets", namespace, name, "revision", "main"],
    );
    let get_repo = || client.get(repo_url.clone()).bearer_auth(&token);
    let repo = send(get_repo())?;
    let repo = if repo.status() == StatusCode::NOT_FOUND {
        let created = send(
            client
                .post(remote::at(&endpoint, &["api", "repos", "create"]))
                .bearer_auth(&token)
                .json(&json!({
                    "organization": namespace,
                    "name": name,
                    "type": "dataset",
                    "private": options.private,
                })),
        )?;
        if created.status() != StatusCode::CONFLICT {
            checked(created, "create dataset repository")?;
        }
        checked(send(get_repo())?, "read dataset repository")?
    } else {
        checked(repo, "read dataset repository")?
    };
    let repo: RepoInfo = repo.json().map_err(http_error)?;
    if repo.private != options.private {
        return Err(invalid_argument(
            "existing Hub repository visibility differs from the requested visibility",
        ));
    }

    let token_url = remote::at(
        &endpoint,
        &[
            "api",
            "datasets",
            namespace,
            name,
            "xet-write-token",
            "main",
        ],
    );
    let mut headers = HeaderMap::new();
    let mut auth = HeaderValue::from_str(&format!("Bearer {token}"))
        .map_err(|_| invalid_argument("invalid Hugging Face token"))?;
    auth.set_sensitive(true);
    headers.insert(AUTHORIZATION, auth);
    let session = XetSessionBuilder::new().build().map_err(xet_error)?;
    let upload = session
        .new_upload_commit()
        .map_err(xet_error)?
        .with_token_refresh_url(token_url.to_string(), headers)
        .build_blocking()
        .map_err(xet_error)?;
    let mut pending = Vec::with_capacity(keys.len());
    for key in &keys {
        let task = upload
            .upload_from_path_blocking(staging.path().join(key), Sha256Policy::Compute)
            .map_err(xet_error)?;
        pending.push((key, task));
    }
    let report = upload.commit_blocking().map_err(xet_error)?;
    let mut body = Vec::new();
    append_line(
        &mut body,
        json!({"key": "header", "value": {
            "summary": options.commit_message, "description": "", "parentCommit": repo.sha,
        }}),
    )?;
    for (key, task) in pending {
        let info = &report
            .uploads
            .get(&task.task_id())
            .ok_or_else(|| io::Error::other(format!("missing upload result for {key}")))?
            .xet_info;
        let oid = info
            .sha256()
            .ok_or_else(|| io::Error::other("Xet returned no SHA-256"))?;
        let size = info
            .file_size()
            .ok_or_else(|| io::Error::other("Xet returned no file size"))?;
        append_line(
            &mut body,
            json!({"key": "lfsFile", "value": {
                "path": key, "algo": "sha256", "oid": oid.to_string(), "size": size,
            }}),
        )?;
    }
    for path in stale_shards(&keys, &repo.siblings) {
        append_line(
            &mut body,
            json!({"key": "deletedFile", "value": {"path": path}}),
        )?;
    }
    let commit_url = remote::at(
        &endpoint,
        &["api", "datasets", namespace, name, "commit", "main"],
    );
    let response = send(
        client
            .post(commit_url)
            .bearer_auth(&token)
            .header("Content-Type", "application/x-ndjson")
            .body(body),
    )?;
    let result: CommitResponse = checked(response, "commit dataset")?
        .json()
        .map_err(http_error)?;
    Ok(result.commit_url)
}

fn shard_split(key: &str) -> Option<&str> {
    let key = key.strip_prefix("data/")?.strip_suffix(".parquet")?;
    let (split, shards) = key.split_once('-')?;
    let (index, count) = shards.split_once("-of-")?;
    [index, count]
        .iter()
        .all(|part| part.len() == 5 && part.bytes().all(|byte| byte.is_ascii_digit()))
        .then_some(split)
}

fn stale_shards<'a>(keys: &[String], files: &'a [RepoFile]) -> Vec<&'a str> {
    let current: BTreeSet<_> = keys.iter().map(String::as_str).collect();
    let splits: BTreeSet<_> = keys.iter().filter_map(|key| shard_split(key)).collect();
    files
        .iter()
        .map(|file| file.rfilename.as_str())
        .filter(|path| !current.contains(path))
        .filter(|path| shard_split(path).is_some_and(|split| splits.contains(split)))
        .collect()
}

fn append_line(body: &mut Vec<u8>, value: serde_json::Value) -> DataResult<()> {
    serde_json::to_writer(&mut *body, &value).map_err(io::Error::other)?;
    body.push(b'\n');
    Ok(())
}

fn send(request: RequestBuilder) -> DataResult<Response> {
    Ok(request.send().map_err(http_error)?)
}

fn checked(response: Response, operation: &str) -> DataResult<Response> {
    if !response.status().is_success() {
        return Err(io::Error::other(format!(
            "{operation}: Hub returned HTTP {}",
            response.status()
        ))
        .into());
    }
    Ok(response)
}

fn http_error(error: reqwest::Error) -> io::Error {
    io::Error::other(error.without_url())
}

fn xet_error(error: xet::error::XetError) -> io::Error {
    io::Error::other(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacing_a_split_only_removes_its_obsolete_shards() {
        let keys = [
            "data/train-00000-of-00002.parquet".into(),
            "data/train-00001-of-00002.parquet".into(),
        ];
        let files = [
            "data/train-00000-of-00001.parquet",
            "data/train-00000-of-00002.parquet",
            "data/test-00000-of-00001.parquet",
            "data/train-backup.parquet",
            "other/train-00000-of-00001.parquet",
        ]
        .map(|name| RepoFile {
            rfilename: name.into(),
        });
        assert_eq!(
            stale_shards(&keys, &files),
            ["data/train-00000-of-00001.parquet"]
        );
    }
}
