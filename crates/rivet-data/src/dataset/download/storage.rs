use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use opendal::layers::RetryLayer;
use opendal::options::{ListOptions, ReaderOptions};
use opendal::{Operator, blocking, services};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::cache_key;
use crate::dataset::storage::{S3Location, parse_storage_url};
pub(super) use crate::dataset::storage::{blocking_operator, object_path, runtime};
use crate::errors::{DataResult, invalid_argument};

pub(super) enum DirectorySource {
    Local(PathBuf),
    Memory { name: String, operator: Operator },
    S3(S3Location),
}

impl DirectorySource {
    pub(super) fn parse(source: &str) -> DataResult<Self> {
        let url = parse_storage_url(source)?;
        if url.scheme() == "file" {
            return url
                .to_file_path()
                .map(Self::Local)
                .map_err(|()| invalid_argument("expected a local file URL"));
        }
        Ok(Self::S3(S3Location::from_url(&url)?))
    }

    pub(super) fn provider(&self) -> &'static str {
        match self {
            Self::Local(_) => "file",
            Self::Memory { .. } => "memory",
            Self::S3(_) => "s3",
        }
    }

    pub(super) fn name(&self) -> &str {
        match self {
            Self::Local(path) => path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("local"),
            Self::Memory { name, .. } => name,
            Self::S3(location) => location
                .prefix
                .rsplit('/')
                .next()
                .filter(|part| !part.is_empty())
                .unwrap_or(&location.bucket),
        }
    }

    pub(super) fn cache_key(&self) -> String {
        match self {
            Self::Local(path) => cache_key(&json!(["file", path.as_os_str().as_encoded_bytes()])),
            Self::Memory { name, .. } => cache_key(&json!(["memory", name])),
            Self::S3(location) => cache_key(&json!([
                "s3",
                location.endpoint,
                location.region,
                location.bucket,
                location.prefix
            ])),
        }
    }

    pub(super) fn s3_operator(&self) -> DataResult<blocking::Operator> {
        match self {
            Self::S3(location) => location.operator(),
            _ => Err(invalid_argument("expected an S3 dataset URI")),
        }
    }

    pub(super) fn snapshot(&self, destination: &Path) -> DataResult<BTreeMap<String, String>> {
        let local_root = match self {
            Self::Local(path) => {
                let root = path.canonicalize()?;
                if !root.is_dir() {
                    return Err(invalid_argument("file dataset source must be a directory"));
                }
                if destination
                    .parent()
                    .unwrap()
                    .canonicalize()?
                    .starts_with(&root)
                {
                    return Err(invalid_argument(
                        "dataset cache must be outside the source directory",
                    ));
                }
                Some(root)
            }
            Self::S3(_) | Self::Memory { .. } => None,
        };

        let operator = match self {
            Self::Local(_) => {
                let root = local_root
                    .as_deref()
                    .and_then(Path::to_str)
                    .ok_or_else(|| {
                        invalid_argument("file dataset directory must be valid UTF-8")
                    })?;
                let _guard = runtime()?.enter();
                let operator = Operator::new(services::Fs::default().root(root))
                    .map_err(io::Error::other)?
                    .layer(RetryLayer::new());
                blocking::Operator::new(operator).map_err(io::Error::other)?
            }
            Self::Memory { operator, .. } => {
                let _guard = runtime()?.enter();
                blocking::Operator::new(operator.clone()).map_err(io::Error::other)?
            }
            Self::S3(_) => self.s3_operator()?,
        };
        fs::create_dir(destination)?;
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
            if entry.metadata().is_dir() {
                continue;
            }
            let name = entry.path();
            let relative = object_path(name)?;
            if let Some(root) = &local_root {
                let source = root.join(relative);
                if source.canonicalize()? != source || !source.is_file() {
                    return Err(invalid_argument(format!(
                        "expected a regular dataset file: {name:?}"
                    )));
                }
            }
            let (size, digest) = copy_object(
                &operator,
                name,
                &destination.join(relative),
                entry.metadata().etag(),
                true,
            )?;
            if local_root.is_none() && size != entry.metadata().content_length() {
                return Err(io::Error::other(format!(
                    "{} object length changed while copying {name:?}",
                    self.provider()
                ))
                .into());
            }
            files.insert(
                format!("data/{name}"),
                digest.ok_or_else(|| {
                    io::Error::other("dataset snapshot did not return a SHA-256 digest")
                })?,
            );
        }
        if files.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "dataset storage directory contains no files",
            )
            .into());
        }
        Ok(files)
    }
}

pub(super) fn copy_object(
    operator: &blocking::Operator,
    name: &str,
    target: &Path,
    etag: Option<&str>,
    hash: bool,
) -> DataResult<(u64, Option<String>)> {
    fs::create_dir_all(super::parent_dir(target)?)?;
    let mut output = fs::File::create_new(target)?;
    let input = operator
        .reader_options(
            name,
            ReaderOptions {
                if_match: etag.map(str::to_owned),
                ..Default::default()
            },
        )
        .and_then(|reader| reader.into_bytes_iterator(..))
        .map_err(io::Error::other)?;
    let mut digest = hash.then(Sha256::new);
    for bytes in input {
        let bytes = bytes?;
        output.write_all(&bytes)?;
        if let Some(digest) = &mut digest {
            digest.update(&bytes);
        }
    }
    Ok((
        output.metadata()?.len(),
        digest.map(|digest| hex::encode(digest.finalize())),
    ))
}
