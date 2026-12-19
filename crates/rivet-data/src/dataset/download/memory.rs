use std::collections::BTreeMap;
use std::io::{self, Cursor, Read};
use std::path::{Path, PathBuf};

use arrow::ipc::reader::{FileReader, StreamReader};
use arrow::record_batch::RecordBatchReader;
use bytes::Bytes;
use opendal::blocking::Operator;
use opendal::options::{ListOptions, ReaderOptions};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use percent_encoding::percent_decode_str;
use sha2::{Digest, Sha256};

use crate::dataset::arrow::MmapArrowTable;
use crate::dataset::download::{DataFiles, DownloadSource, parse_url, remote, storage, transfer};
use crate::dataset::prepare::{align_batch, merged_schema};
use crate::dataset::selection::{infer_splits, match_selection};
use crate::errors::{DataResult, invalid_argument};

/// Read selected remote Arrow or Parquet splits without creating any files.
/// The byte limit accounts for retained batches and input buffers. A decoder
/// can temporarily allocate memory before the size of a batch can be checked.
pub fn load_remote_arrow_into_memory(
    source: &str,
    revision: Option<&str>,
    split: Option<&str>,
    selection: Option<&DataFiles>,
    byte_limit: usize,
) -> DataResult<BTreeMap<String, MmapArrowTable>> {
    if byte_limit == 0 {
        return Err(invalid_argument("memory_limit_bytes must be positive"));
    }
    let input = match DownloadSource::parse(source)? {
        DownloadSource::HuggingFace(repo) => {
            let repository = remote::inspect_hf(repo, revision)?;
            // Xet may create its own persistent cache. Use HTTP for memory-only reads.
            let operator = repository.operator(repo, true)?;
            Input::HuggingFace {
                repo,
                repository,
                operator,
            }
        }
        DownloadSource::Http(url) if revision.is_none() => {
            let url = parse_url(url)?;
            let name = percent_decode_str(url.path().rsplit('/').next().unwrap_or_default())
                .decode_utf8()
                .map_err(invalid_argument)?;
            let path = storage::object_path(&name)?.to_owned();
            Input::Http { url, path }
        }
        DownloadSource::Directory { directory, .. }
            if directory.provider() == "s3" && revision.is_none() =>
        {
            let operator = directory.s3_operator()?;
            let entries = operator
                .lister_options(
                    "/",
                    ListOptions {
                        recursive: true,
                        ..Default::default()
                    },
                )
                .map_err(io::Error::other)?;
            let mut files = BTreeMap::new();
            for entry in entries {
                let entry = entry.map_err(io::Error::other)?;
                if entry.metadata().is_file() {
                    let path = storage::object_path(entry.path())?.to_owned();
                    let metadata = entry.metadata();
                    files.insert(
                        path,
                        (
                            metadata.content_length(),
                            metadata.etag().map(str::to_owned),
                        ),
                    );
                }
            }
            Input::S3 { operator, files }
        }
        _ => {
            return Err(invalid_argument(
                "memory loading supports HTTP(S), Hugging Face, and S3; revision is only supported for Hugging Face",
            ));
        }
    };
    let candidates = match &input {
        Input::Http { path, .. } => vec![path.clone()],
        Input::HuggingFace { repository, .. } => repository.paths.keys().cloned().collect(),
        Input::S3 { files, .. } => files.keys().cloned().collect(),
    };
    let directory = !matches!(input, Input::Http { .. });
    let candidates = candidates
        .into_iter()
        .filter(|path| format(path).is_ok())
        .collect::<Vec<_>>();
    let mut groups = match selection {
        Some(selection) => match_selection(&candidates, Path::new(""), selection)?,
        None => infer_splits(candidates, Path::new(""), directory)?,
    };
    if let Some(split) = split {
        let paths = groups.remove(split).ok_or_else(|| {
            invalid_argument(format!(
                "split {split:?} not found; available splits: {}",
                groups.keys().cloned().collect::<Vec<_>>().join(", ")
            ))
        })?;
        groups = BTreeMap::from([(split.to_owned(), paths)]);
    }
    if groups.is_empty() {
        return Err(invalid_argument(
            "no Arrow or Parquet files selected for memory loading",
        ));
    }

    let mut remaining = byte_limit;
    let mut tables = BTreeMap::new();
    for (split, paths) in groups {
        let mut schemas = Vec::new();
        let mut batches = Vec::new();
        for path in paths {
            let bytes = input.read(&path, remaining)?;
            let raw_size = bytes.len();
            let mut reader: Box<dyn RecordBatchReader> = match format(&path)? {
                Format::Parquet => Box::new(
                    ParquetRecordBatchReaderBuilder::try_new(bytes)
                        .map_err(arrow::error::ArrowError::from)?
                        .with_batch_size(4096)
                        .build()
                        .map_err(arrow::error::ArrowError::from)?,
                ),
                Format::Arrow if bytes.starts_with(b"ARROW1") => {
                    Box::new(FileReader::try_new(Cursor::new(bytes), None)?)
                }
                Format::Arrow => Box::new(StreamReader::try_new(Cursor::new(bytes), None)?),
            };
            schemas.push(reader.schema());
            for batch in &mut reader {
                let batch = batch?;
                let size = batch.get_array_memory_size();
                if size > remaining.saturating_sub(raw_size) {
                    return Err(memory_limit());
                }
                remaining -= size;
                batches.push(batch);
            }
        }
        let schema = merged_schema(schemas)?;
        let batches = batches
            .into_iter()
            .map(|batch| {
                let original_size = batch.get_array_memory_size();
                let batch = align_batch(batch, &schema)?;
                remaining = remaining
                    .saturating_add(original_size)
                    .checked_sub(batch.get_array_memory_size())
                    .ok_or_else(memory_limit)?;
                Ok::<_, crate::errors::DataError>(batch)
            })
            .collect::<DataResult<Vec<_>>>()?;
        tables.insert(split, MmapArrowTable::from_batches(schema, batches)?);
    }
    Ok(tables)
}

enum Format {
    Parquet,
    Arrow,
}

fn format(path: &Path) -> DataResult<Format> {
    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "parquet" => Ok(Format::Parquet),
        "arrow" | "ipc" | "feather" => Ok(Format::Arrow),
        _ => Err(invalid_argument(
            "memory loading supports Arrow IPC and Parquet files",
        )),
    }
}

enum Input<'a> {
    Http {
        url: url::Url,
        path: PathBuf,
    },
    HuggingFace {
        repo: &'a str,
        repository: remote::HfRepository,
        operator: Option<Operator>,
    },
    S3 {
        operator: Operator,
        files: BTreeMap<PathBuf, (u64, Option<String>)>,
    },
}

impl Input<'_> {
    fn read(&self, path: &Path, limit: usize) -> DataResult<Bytes> {
        let bytes = match self {
            Self::Http { url, .. } => transfer::read_http(url, limit)?,
            Self::HuggingFace {
                repo,
                repository,
                operator,
            } => {
                let object = repository.paths[path].as_ref();
                if object.is_some_and(|object| object.size > limit as u64) {
                    return Err(memory_limit());
                }
                let bytes = match operator {
                    Some(operator) => read_object(operator, path, None, limit)?,
                    None => {
                        let url = repository.file_url(repo, path);
                        transfer::request(
                            || repository.get(url.clone()),
                            "read Hugging Face file into memory",
                            |response| read_limited(response, limit),
                        )?
                    }
                };
                if let Some(object) = object
                    && (bytes.len() as u64 != object.size
                        || hex::encode(Sha256::digest(&bytes)) != object.oid)
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Hugging Face LFS size or SHA-256 mismatch",
                    )
                    .into());
                }
                bytes
            }
            Self::S3 { operator, files } => {
                let (size, etag) = &files[path];
                if *size > limit as u64 {
                    return Err(memory_limit());
                }
                let bytes = read_object(operator, path, etag.as_deref(), limit)?;
                if bytes.len() as u64 != *size {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "S3 object length changed during read",
                    )
                    .into());
                }
                bytes
            }
        };
        Ok(Bytes::from(bytes))
    }
}

fn read_object(
    operator: &Operator,
    path: &Path,
    etag: Option<&str>,
    limit: usize,
) -> DataResult<Vec<u8>> {
    let reader = operator
        .reader_options(
            path.to_str()
                .ok_or_else(|| invalid_argument("expected UTF-8 object path"))?,
            ReaderOptions {
                if_match: etag.map(str::to_owned),
                ..Default::default()
            },
        )
        .and_then(|reader| reader.into_std_read(..))
        .map_err(io::Error::other)?;
    Ok(read_limited(reader, limit)?)
}

pub(super) fn read_limited(reader: impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader
        .take((limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(limit_error());
    }
    Ok(bytes)
}

fn limit_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "dataset exceeds memory_limit_bytes",
    )
}

fn memory_limit() -> crate::errors::DataError {
    limit_error().into()
}
