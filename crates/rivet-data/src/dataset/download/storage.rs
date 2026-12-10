use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use opendal::layers::RetryLayer;
use opendal::options::{ListOptions, ReaderOptions};
use opendal::{Operator, blocking, services};
use percent_encoding::percent_decode_str;
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::runtime::Runtime;

use super::{cache_key, parse_url, relative_path};
use crate::errors::{DataResult, invalid_argument};

pub(super) enum DirectorySource {
    Local(PathBuf),
    Memory {
        name: String,
        operator: Operator,
    },
    S3 {
        bucket: String,
        prefix: String,
        endpoint: Option<String>,
        region: String,
        dotenv: BTreeMap<String, String>,
    },
}

fn s3_dotenv() -> DataResult<BTreeMap<String, String>> {
    // Parse without modifying the process environment, which Rust and Python
    // callers may already be reading from other threads.
    let entries = match dotenvy::dotenv_iter() {
        Ok(entries) => entries,
        Err(error) if error.not_found() => return Ok(BTreeMap::new()),
        Err(_) => return Err(invalid_argument("could not open .env for S3 configuration")),
    };
    let mut values = BTreeMap::new();
    for entry in entries {
        let (key, value) =
            entry.map_err(|_| invalid_argument("could not parse .env for S3 configuration"))?;
        if key.starts_with("AWS_") {
            values.entry(key).or_insert(value);
        }
    }
    Ok(values)
}

fn s3_setting(keys: &[&str], dotenv: &BTreeMap<String, String>) -> Option<String> {
    keys.iter()
        .find_map(|key| std::env::var(key).ok())
        .or_else(|| keys.iter().find_map(|key| dotenv.get(*key).cloned()))
}

impl DirectorySource {
    pub(super) fn parse(source: &str) -> DataResult<Self> {
        let url = parse_url(source)?;
        if !url.username().is_empty()
            || url.password().is_some()
            || url.port().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(invalid_argument("invalid dataset storage URL"));
        }
        if url.scheme() == "file" {
            return url
                .to_file_path()
                .map(Self::Local)
                .map_err(|()| invalid_argument("expected a local file URL"));
        }
        let bucket = url
            .host_str()
            .filter(|name| {
                !name.is_empty()
                    && name.bytes().all(|byte| {
                        byte.is_ascii_lowercase()
                            || byte.is_ascii_digit()
                            || matches!(byte, b'.' | b'-')
                    })
            })
            .ok_or_else(|| invalid_argument("expected an S3 bucket name"))?;
        let prefix = percent_decode_str(url.path().trim_matches('/'))
            .decode_utf8()
            .map_err(invalid_argument)?;
        if !prefix.is_empty() {
            object_path(&prefix)?;
        }
        let dotenv = s3_dotenv()?;
        let endpoint = s3_setting(
            &[
                "AWS_ENDPOINT_URL_S3",
                "AWS_ENDPOINT_URL",
                "AWS_ENDPOINT",
                "AWS_S3_ENDPOINT",
            ],
            &dotenv,
        )
        .map(|value| value.trim_end_matches('/').to_owned());
        if let Some(endpoint) = &endpoint {
            let url =
                parse_url(endpoint).map_err(|_| invalid_argument("invalid S3 endpoint URL"))?;
            if !matches!(url.scheme(), "http" | "https")
                || url.host().is_none()
                || !url.username().is_empty()
                || url.password().is_some()
                || url.query().is_some()
                || url.fragment().is_some()
            {
                return Err(invalid_argument("invalid S3 endpoint URL"));
            }
        }
        let region = s3_setting(&["AWS_REGION", "AWS_DEFAULT_REGION"], &dotenv)
            .unwrap_or_else(|| "us-east-1".to_owned());
        Ok(Self::S3 {
            bucket: bucket.to_owned(),
            prefix: prefix.into_owned(),
            endpoint,
            region,
            dotenv,
        })
    }

    pub(super) fn provider(&self) -> &'static str {
        match self {
            Self::Local(_) => "file",
            Self::Memory { .. } => "memory",
            Self::S3 { .. } => "s3",
        }
    }

    pub(super) fn name(&self) -> &str {
        match self {
            Self::Local(path) => path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("local"),
            Self::Memory { name, .. } => name,
            Self::S3 { bucket, prefix, .. } => prefix
                .rsplit('/')
                .next()
                .filter(|part| !part.is_empty())
                .unwrap_or(bucket),
        }
    }

    pub(super) fn cache_key(&self) -> String {
        match self {
            Self::Local(path) => cache_key(&json!(["file", path.as_os_str().as_encoded_bytes()])),
            Self::Memory { name, .. } => cache_key(&json!(["memory", name])),
            Self::S3 {
                bucket,
                prefix,
                endpoint,
                region,
                ..
            } => cache_key(&json!(["s3", endpoint, region, bucket, prefix])),
        }
    }

    pub(super) fn s3_operator(&self) -> DataResult<blocking::Operator> {
        let Self::S3 {
            bucket,
            prefix,
            endpoint,
            region,
            dotenv,
        } = self
        else {
            return Err(invalid_argument("expected an S3 dataset URI"));
        };
        let mut builder = services::S3::default()
            .bucket(bucket)
            .root(prefix)
            .region(region)
            .default_region("us-east-1");
        if let Some(endpoint) = endpoint {
            builder = builder.endpoint(endpoint);
        }
        let credential_keys = [
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
        ];
        if credential_keys
            .iter()
            .all(|key| std::env::var_os(key).is_none())
            && let (Some(access_key), Some(secret_key)) = (
                dotenv.get(credential_keys[0]),
                dotenv.get(credential_keys[1]),
            )
        {
            builder = builder
                .access_key_id(access_key)
                .secret_access_key(secret_key);
            if let Some(token) = dotenv.get(credential_keys[2]) {
                builder = builder.session_token(token);
            }
        }
        blocking_operator(builder)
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
            Self::S3 { .. } | Self::Memory { .. } => None,
        };

        let operator = match self {
            Self::Local(_) => {
                let root = local_root
                    .as_deref()
                    .and_then(Path::to_str)
                    .ok_or_else(|| {
                        invalid_argument("file dataset directory must be valid UTF-8")
                    })?;
                blocking_operator(services::Fs::default().root(root))?
            }
            Self::Memory { operator, .. } => {
                let _guard = runtime()?.enter();
                blocking::Operator::new(operator.clone()).map_err(io::Error::other)?
            }
            Self::S3 { .. } => self.s3_operator()?,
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
            files.insert(format!("data/{name}"), digest.expect("requested SHA-256"));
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

pub(super) fn blocking_operator(builder: impl opendal::Builder) -> DataResult<blocking::Operator> {
    let _guard = runtime()?.enter();
    opendal::install_default();
    let operator = Operator::new(builder)
        .map_err(io::Error::other)?
        .layer(RetryLayer::new());
    blocking::Operator::new(operator).map_err(|error| io::Error::other(error).into())
}

pub(super) fn copy_object(
    operator: &blocking::Operator,
    name: &str,
    target: &Path,
    etag: Option<&str>,
    hash: bool,
) -> DataResult<(u64, Option<String>)> {
    fs::create_dir_all(target.parent().unwrap())?;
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

pub(super) fn runtime() -> io::Result<&'static Runtime> {
    static RUNTIME: OnceLock<io::Result<Runtime>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
        })
        .as_ref()
        .map_err(|error| io::Error::new(error.kind(), error.to_string()))
}

pub(super) fn object_path(name: &str) -> DataResult<&Path> {
    if name.contains('\\')
        || (cfg!(windows) && name.contains(':'))
        || name.split('/').any(|part| matches!(part, "" | "." | ".."))
    {
        return Err(invalid_argument(format!(
            "invalid dataset object path: {name:?}"
        )));
    }
    relative_path(name)
}
