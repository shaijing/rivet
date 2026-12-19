use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use bytes::Bytes;
use opendal::blocking::Operator;
use opendal::options::WriteOptions;
use walkdir::WalkDir;

use crate::dataset::DataFiles;
use crate::dataset::publish::parquet::{HubSharding, prepare_splits, shard_split};
use crate::dataset::storage::{S3Location, object_path, parse_storage_url};
use crate::errors::{DataResult, invalid_argument};

const UPLOAD_CHUNK_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct S3PublishOptions {
    /// Allow replacement of existing objects with matching keys.
    pub overwrite: bool,
    pub data_files: Option<DataFiles>,
    pub sharding: HubSharding,
}

/// Prepare a local dataset as Parquet and publish it to an S3 prefix.
///
/// Uses the same layout and sharding as Hugging Face publishing. If replacing a
/// split would leave older shards visible, use a new prefix. S3 commits each
/// object independently, so a partial upload may leave completed objects.
pub fn publish_to_s3(
    source: impl AsRef<Path>,
    destination: &str,
    options: &S3PublishOptions,
) -> DataResult<Vec<String>> {
    let location = upload_location(destination)?;
    let staging = tempfile::tempdir()?;
    let keys = prepare_splits(
        source.as_ref(),
        staging.path(),
        options.data_files.as_ref(),
        options.sharding,
    )?;
    let operator = location.operator()?;
    let current: BTreeSet<_> = keys.iter().map(String::as_str).collect();
    let splits: BTreeSet<_> = keys.iter().filter_map(|key| shard_split(key)).collect();
    for entry in operator.lister("data/").map_err(io::Error::other)? {
        let entry = entry.map_err(io::Error::other)?;
        let key = entry.path();
        if !current.contains(key) && shard_split(key).is_some_and(|split| splits.contains(split)) {
            return Err(invalid_argument(format!(
                "S3 prefix contains an obsolete shard {key:?}; publish to a new prefix"
            )));
        }
    }
    upload_files(
        &operator,
        keys.into_iter().map(|key| {
            let path = staging.path().join(&key);
            (key, path)
        }),
        options.overwrite,
    )
}

/// Upload a local file or directory to an S3 prefix.
///
/// Directories preserve relative paths. A single file keeps its basename.
/// Returns the object keys relative to the destination prefix.
/// When `overwrite` is false, S3 rejects writes to existing keys.
/// If a directory upload fails, objects already uploaded remain committed.
pub fn upload_dataset(
    source: impl AsRef<Path>,
    destination: &str,
    overwrite: bool,
) -> DataResult<Vec<String>> {
    let location = upload_location(destination)?;
    let source = source.as_ref();
    let file_type = fs::symlink_metadata(source)?.file_type();
    let mut files = Vec::new();
    if file_type.is_file() {
        let name = source
            .file_name()
            .ok_or_else(|| invalid_argument("expected a file name"))?;
        files.push((upload_key(Path::new(name))?, source.to_owned()));
    } else if file_type.is_dir() {
        for entry in WalkDir::new(source).min_depth(1).sort_by_file_name() {
            let entry = entry.map_err(io::Error::from)?;
            if entry.file_type().is_dir() {
                continue;
            }
            if !entry.file_type().is_file() {
                return Err(invalid_argument(format!(
                    "dataset upload requires regular files: {:?}",
                    entry.path()
                )));
            }
            let path = entry.into_path();
            let relative = path
                .strip_prefix(source)
                .map_err(|_| invalid_argument("invalid dataset upload path"))?;
            files.push((upload_key(relative)?, path));
        }
    } else {
        return Err(invalid_argument(
            "dataset upload requires a regular file or directory",
        ));
    }
    if files.is_empty() {
        return Err(invalid_argument("dataset upload source contains no files"));
    }

    upload_files(&location.operator()?, files, overwrite)
}

fn upload_location(destination: &str) -> DataResult<S3Location> {
    if !destination.starts_with("s3://") {
        return Err(invalid_argument(
            "dataset upload requires an s3:// destination prefix",
        ));
    }
    S3Location::from_url(&parse_storage_url(destination)?)
}

fn upload_files(
    operator: &Operator,
    files: impl IntoIterator<Item = (String, std::path::PathBuf)>,
    overwrite: bool,
) -> DataResult<Vec<String>> {
    files
        .into_iter()
        .map(|(key, path)| {
            upload_file(operator, &key, &path, overwrite)?;
            Ok(key)
        })
        .collect()
}

fn upload_key(path: &Path) -> DataResult<String> {
    let parts = path
        .iter()
        .map(|part| {
            part.to_str()
                .ok_or_else(|| invalid_argument("expected a UTF-8 file name"))
        })
        .collect::<DataResult<Vec<_>>>()?;
    let key = parts.join("/");
    object_path(&key)?;
    Ok(key)
}

fn upload_file(operator: &Operator, key: &str, path: &Path, overwrite: bool) -> io::Result<()> {
    let mut source = BufReader::with_capacity(UPLOAD_CHUNK_BYTES, File::open(path)?);
    let mut writer = operator
        .writer_options(
            key,
            WriteOptions {
                chunk: Some(UPLOAD_CHUNK_BYTES),
                if_not_exists: !overwrite,
                ..Default::default()
            },
        )
        .map_err(io::Error::other)?;

    let result = (|| {
        loop {
            let bytes = source.fill_buf()?;
            if bytes.is_empty() {
                break;
            }
            writer
                .write(Bytes::copy_from_slice(bytes))
                .map_err(io::Error::other)?;
            let len = bytes.len();
            source.consume(len);
        }
        writer.close().map_err(io::Error::other)?;
        Ok(())
    })();
    if let Err(error) = result {
        return match writer.abort() {
            Ok(()) => Err(error),
            Err(abort_error) => Err(io::Error::new(
                error.kind(),
                format!("{error}; upload abort failed: {abort_error}"),
            )),
        };
    }
    Ok(())
}
