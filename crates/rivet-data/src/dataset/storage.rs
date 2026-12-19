use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::OnceLock;

use opendal::layers::RetryLayer;
use opendal::{Operator, blocking, services};
use percent_encoding::percent_decode_str;
use tokio::runtime::Runtime;
use url::Url;

use crate::dataset::network::opendal_transport;
use crate::dataset::remote::parse_url;
use crate::dataset::selection::relative_path;
use crate::errors::{DataResult, invalid_argument};

pub(super) struct S3Location {
    pub(super) bucket: String,
    pub(super) prefix: String,
    pub(super) endpoint: Option<String>,
    pub(super) region: String,
    dotenv: BTreeMap<String, String>,
}

pub(super) fn parse_storage_url(source: &str) -> DataResult<Url> {
    let url = parse_url(source)?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.port().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(invalid_argument("invalid dataset storage URL"));
    }
    Ok(url)
}

impl S3Location {
    pub(super) fn from_url(url: &Url) -> DataResult<Self> {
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
        Ok(Self {
            bucket: bucket.to_owned(),
            prefix: prefix.into_owned(),
            endpoint,
            region,
            dotenv,
        })
    }

    pub(super) fn operator(&self) -> DataResult<blocking::Operator> {
        let Self {
            bucket,
            prefix,
            endpoint,
            region,
            dotenv,
        } = self;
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

pub(super) fn blocking_operator(builder: impl opendal::Builder) -> DataResult<blocking::Operator> {
    let _guard = runtime()?.enter();
    let operator = Operator::new(builder).map_err(io::Error::other)?;
    let operator = opendal_transport(operator)?.layer(RetryLayer::new());
    blocking::Operator::new(operator).map_err(|error| io::Error::other(error).into())
}

pub(super) fn runtime() -> io::Result<&'static Runtime> {
    static RUNTIME: OnceLock<io::Result<Runtime>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            // Install the Tokio executor used by OpenDAL retry timers.
            opendal::install_default();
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
