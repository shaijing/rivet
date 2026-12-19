use std::fs::{self, File};
use std::io::{self, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::error::ArrowError;
use arrow::record_batch::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

use crate::dataset::DataFiles;
use crate::dataset::prepare::{align_batch, merged_schema, open_file};
use crate::dataset::publish::image_folder::ImageFolder;
use crate::dataset::selection::select_files_if_present;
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

pub(super) fn prepare_splits(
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
    let groups = select_files_if_present(&source, base, data_files, Some(output))?;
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

pub(super) fn shard_split(key: &str) -> Option<&str> {
    let key = key.strip_prefix("data/")?.strip_suffix(".parquet")?;
    let (split, shards) = key.split_once('-')?;
    let (index, count) = shards.split_once("-of-")?;
    [index, count]
        .iter()
        .all(|part| part.len() == 5 && part.bytes().all(|byte| byte.is_ascii_digit()))
        .then_some(split)
}
