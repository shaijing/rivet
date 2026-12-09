//! HTTP retries and validator-bound partial transfers.

use std::fs;
use std::io::{self, Read};
use std::path::Path;
use std::time::{Duration, SystemTime};

use bytes::Buf;
use http::{HeaderMap, StatusCode, header};
use opendal::raw::oio::ReadStream;
use opendal::{Buffer, HttpBody, HttpTransporter};
use opendal_http_transport_reqwest::ReqwestTransport;
use reqwest::blocking::{RequestBuilder, Response};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::errors::DataResult;

const ATTEMPTS: u32 = 4;

fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let value = headers.get(header::RETRY_AFTER)?.to_str().ok()?;
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(Duration::from_secs(seconds));
    }
    let date = httpdate::parse_http_date(value).ok()?;
    Some(date.duration_since(SystemTime::now()).unwrap_or_default())
}

struct AttemptError {
    error: io::Error,
    retry: bool,
    delay: Option<Duration>,
}

fn try_request<T>(
    request: RequestBuilder,
    receive: impl FnOnce(Response) -> io::Result<T>,
) -> Result<T, AttemptError> {
    match request.send() {
        Ok(response) if response.status().is_success() => receive(response).map_err(body_attempt),
        Ok(response) => Err(status_attempt(response.status(), response.headers())),
        Err(error) => Err(request_attempt(error)),
    }
}

fn request_attempt(error: reqwest::Error) -> AttemptError {
    let retry = error.is_connect()
        || error.is_timeout()
        || error.is_request() && !error.is_builder() && !error.is_redirect();
    AttemptError {
        error: io::Error::other(error.without_url()),
        retry,
        delay: None,
    }
}

fn status_attempt(status: StatusCode, headers: &HeaderMap) -> AttemptError {
    AttemptError {
        error: io::Error::other(format!("HTTP {status}")),
        retry: matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504),
        delay: retry_after(headers),
    }
}

fn body_attempt(error: io::Error) -> AttemptError {
    let retry = matches!(
        error.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::UnexpectedEof
    ) || error
        .get_ref()
        .and_then(|error| error.downcast_ref::<reqwest::Error>())
        .is_some_and(|err| err.is_body() || err.is_timeout() || err.is_decode());
    AttemptError {
        error,
        retry,
        delay: None,
    }
}

fn retry<T>(
    context: &str,
    mut attempt_request: impl FnMut() -> Result<T, AttemptError>,
) -> DataResult<T> {
    for attempt in 0..ATTEMPTS {
        let AttemptError {
            error,
            retry,
            delay,
        } = match attempt_request() {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        if !retry || attempt + 1 == ATTEMPTS {
            // Streaming errors can carry redirected URLs in their source.
            let kind = error.kind();
            let error = if error
                .get_ref()
                .is_some_and(|inner| inner.is::<reqwest::Error>())
            {
                error
                    .into_inner()
                    .unwrap()
                    .downcast::<reqwest::Error>()
                    .unwrap()
                    .without_url()
                    .to_string()
            } else {
                error.to_string()
            };
            return Err(io::Error::new(kind, format!("{context}: {error}")).into());
        }
        let delay = delay.unwrap_or_else(|| Duration::from_millis(200 << attempt));
        if delay > Duration::from_secs(60) {
            return Err(io::Error::other(format!(
                "{context}: {error}; Retry-After exceeds 60 seconds"
            ))
            .into());
        }
        std::thread::sleep(delay);
    }
    unreachable!()
}

pub(super) fn request<T>(
    build: impl Fn() -> RequestBuilder,
    context: &str,
    mut receive: impl FnMut(Response) -> io::Result<T>,
) -> DataResult<T> {
    retry(context, || try_request(build(), &mut receive))
}

pub(super) fn json_body<T: serde::de::DeserializeOwned>(mut response: Response) -> io::Result<T> {
    use std::io::Read;
    let mut body = Vec::new();
    response.read_to_end(&mut body)?;
    serde_json::from_slice(&body).map_err(io::Error::from)
}

#[derive(Debug, serde::Serialize, Deserialize)]
struct PartialDownload {
    etag: String,
    size: u64,
}

const MIN_PARTIAL_SIZE: u64 = 1024 * 1024;
const PARTIAL_MAX_AGE: Duration = Duration::from_secs(24 * 60 * 60);

fn strong_etag(value: &str) -> bool {
    value.len() >= 2
        && value.starts_with('"')
        && value.ends_with('"')
        && value[1..value.len() - 1]
            .bytes()
            .all(|byte| byte == b'!' || (b'#'..=b'~').contains(&byte))
}

struct FileResponse<R> {
    status: StatusCode,
    headers: HeaderMap,
    length: Option<u64>,
    body: R,
}

impl<R> FileResponse<R> {
    fn etag(&self) -> Option<&str> {
        self.headers.get(header::ETAG)?.to_str().ok()
    }

    fn identity_encoding(&self) -> bool {
        self.headers
            .get(header::CONTENT_ENCODING)
            .is_none_or(|value| value.as_bytes().eq_ignore_ascii_case(b"identity"))
    }
}

fn partial_state(root: &Path) -> Option<(PartialDownload, u64)> {
    let state: PartialDownload =
        serde_json::from_reader(fs::File::open(root.join("version.json")).ok()?).ok()?;
    let file = fs::metadata(root.join("body")).ok()?;
    let length = file.len();
    (strong_etag(&state.etag)
        && state.size >= MIN_PARTIAL_SIZE
        && length > 0
        && length < state.size
        && !partial_expired(&root.join("body")))
    .then_some((state, length))
}

fn partial_expired(path: &Path) -> bool {
    path.metadata()
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .is_some_and(|age| age >= PARTIAL_MAX_AGE)
}

fn clear_partial(root: &Path) -> io::Result<()> {
    match fs::remove_dir_all(root) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

pub(super) fn prune_partials(cache: &Path) -> DataResult<()> {
    use std::fs::TryLockError;
    let entries = match fs::read_dir(cache) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if !entry.file_type()?.is_dir()
            || !entry.file_name().to_str().is_some_and(super::valid_key)
            || !partial_expired(&path) && !partial_expired(&path.join("body"))
        {
            continue;
        }
        let lock = super::cache::open_entry_lock(&path)?;
        match lock.try_lock() {
            Ok(()) => {
                let body = path.join("body");
                if partial_expired(&body) || !body.exists() && partial_expired(&path) {
                    clear_partial(&path)?;
                }
            }
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
    }
    Ok(())
}

fn matching_range(
    response: &FileResponse<impl Read>,
    state: &PartialDownload,
    offset: u64,
) -> bool {
    let Some(range) = response
        .headers
        .get(header::CONTENT_RANGE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("bytes "))
    else {
        return false;
    };
    let Some((bounds, total)) = range.split_once('/') else {
        return false;
    };
    let Some((start, end)) = bounds.split_once('-') else {
        return false;
    };
    start.parse::<u64>() == Ok(offset)
        && end.parse::<u64>() == Ok(state.size - 1)
        && total.parse::<u64>() == Ok(state.size)
        && response.length == Some(state.size - offset)
        && response.etag() == Some(state.etag.as_str())
        && response.identity_encoding()
}

pub(super) struct SavedBody {
    pub size: u64,
    pub etag: Option<String>,
    pub sha256: Option<String>,
}

fn copy_body(
    response: &mut impl Read,
    file: &mut fs::File,
    digest: &mut Option<Sha256>,
    expected: Option<u64>,
) -> io::Result<u64> {
    use std::io::Write;

    let mut buffer = [0; 64 * 1024];
    let mut size = 0;
    loop {
        let count = response.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        size += count as u64;
        if expected.is_some_and(|expected| size > expected) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP response exceeds expected length",
            ));
        }
        let bytes = &buffer[..count];
        file.write_all(bytes)?;
        if let Some(digest) = digest {
            digest.update(bytes);
        }
    }
    if expected.is_some_and(|expected| expected != size) {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "HTTP response length mismatch",
        ));
    }
    Ok(size)
}

fn save(
    mut response: FileResponse<impl Read>,
    target: &Path,
    partial: &Path,
    previous: Option<(PartialDownload, u64)>,
    hash: bool,
    expected_digest: Option<&str>,
) -> io::Result<SavedBody> {
    let status = response.status;
    let etag = response.etag().map(str::to_owned);
    let body = partial.join("body");
    let mut digest = hash.then(Sha256::new);
    let resumed = if status == reqwest::StatusCode::PARTIAL_CONTENT {
        if let Some((state, offset)) = previous
            .as_ref()
            .filter(|(state, offset)| matching_range(&response, state, *offset))
        {
            Some((state, *offset))
        } else {
            clear_partial(partial)?;
            return Err(io::Error::new(
                if previous.is_some() {
                    io::ErrorKind::UnexpectedEof
                } else {
                    io::ErrorKind::InvalidData
                },
                "unexpected HTTP Content-Range or version validator",
            ));
        }
    } else {
        clear_partial(partial)?;
        if !status.is_success() {
            let kind = if previous.is_some() && status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE
            {
                io::ErrorKind::UnexpectedEof
            } else {
                io::ErrorKind::InvalidData
            };
            return Err(io::Error::new(
                kind,
                format!("unexpected HTTP {status} for file download"),
            ));
        }
        None
    };

    let expected = response.length;
    let persist = resumed.is_some()
        || response.identity_encoding()
            && expected.is_some_and(|length| length >= MIN_PARTIAL_SIZE)
            && etag.as_deref().is_some_and(strong_etag);
    let size = if persist {
        let mut file = if let Some((_, offset)) = resumed {
            if let Some(digest) = &mut digest {
                hash_prefix(&body, digest, offset)?;
            }
            fs::OpenOptions::new().append(true).open(&body)?
        } else {
            fs::create_dir_all(partial)?;
            let file = fs::File::create_new(&body)?;
            let state = PartialDownload {
                etag: etag.clone().unwrap(),
                size: expected.unwrap(),
            };
            serde_json::to_writer(fs::File::create(partial.join("version.json"))?, &state)?;
            file
        };
        let result = copy_body(&mut response.body, &mut file, &mut digest, expected);
        drop(file);
        if result
            .as_ref()
            .is_err_and(|error| error.kind() == io::ErrorKind::InvalidData)
        {
            clear_partial(partial)?;
        }
        result? + resumed.map_or(0, |(_, offset)| offset)
    } else {
        let mut file = tempfile::NamedTempFile::new_in(target.parent().unwrap())?;
        let size = copy_body(
            &mut response.body,
            file.as_file_mut(),
            &mut digest,
            expected,
        )?;
        let sha256 = verify_digest(digest, expected_digest)?;
        file.persist_noclobber(target)
            .map_err(|error| error.error)?;
        return Ok(SavedBody { size, etag, sha256 });
    };

    let sha256 = match verify_digest(digest, expected_digest) {
        Ok(digest) => digest,
        Err(error) => {
            clear_partial(partial)?;
            return Err(error);
        }
    };
    fs::rename(&body, target)?;
    clear_partial(partial)?;
    Ok(SavedBody { size, etag, sha256 })
}

fn hash_prefix(path: &Path, digest: &mut Sha256, size: u64) -> io::Result<()> {
    use std::io::{BufRead, BufReader};
    let mut reader = BufReader::new(fs::File::open(path)?);
    let mut remaining = size;
    while remaining > 0 {
        let bytes = reader.fill_buf()?;
        if bytes.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "cached HTTP partial is truncated",
            ));
        }
        let count = remaining.min(bytes.len() as u64) as usize;
        digest.update(&bytes[..count]);
        reader.consume(count);
        remaining -= count as u64;
    }
    Ok(())
}

fn verify_digest(digest: Option<Sha256>, expected: Option<&str>) -> io::Result<Option<String>> {
    let actual = digest.map(|hash| hex::encode(hash.finalize()));
    if expected.is_some_and(|expected| {
        !actual
            .as_deref()
            .is_some_and(|hash| hash.eq_ignore_ascii_case(expected))
    }) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "HTTP download SHA-256 mismatch",
        ));
    }
    Ok(actual)
}

pub(super) fn download(
    build: impl Fn() -> RequestBuilder,
    context: &str,
    target: &Path,
    partial: &Path,
    hash: bool,
    expected: Option<&str>,
) -> DataResult<SavedBody> {
    download_file(context, target, partial, hash, expected, |headers| {
        let response = build().headers(headers).send().map_err(request_attempt)?;
        Ok(FileResponse {
            status: response.status(),
            headers: response.headers().clone(),
            length: response.content_length(),
            body: response,
        })
    })
}

// Use the same HTTP transport as OpenDAL services, with the raw response
// status and headers needed for Rivet's validator-bound resume protocol.
pub(super) fn download_http(
    url: &url::Url,
    context: &str,
    target: &Path,
    partial: &Path,
    expected: Option<&str>,
) -> DataResult<SavedBody> {
    let runtime = super::storage::runtime()?;
    let transport = http_transport()?;

    download_file(context, target, partial, true, expected, |headers| {
        let mut request = http::Request::get(url.as_str());
        if let Some(request_headers) = request.headers_mut() {
            *request_headers = headers;
        }
        let request = request.body(Buffer::new()).map_err(|_| AttemptError {
            error: io::Error::new(io::ErrorKind::InvalidInput, "invalid HTTP download request"),
            retry: false,
            delay: None,
        })?;
        let (parts, body) = runtime
            .block_on(transport.fetch(request))
            .map_err(opendal_attempt)?
            .into_parts();
        let length = parts
            .headers
            .get(header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse().ok());
        Ok(FileResponse {
            status: parts.status,
            headers: parts.headers,
            length,
            body: TransportBody {
                runtime,
                body,
                pending: Buffer::new(),
            },
        })
    })
}

fn http_transport() -> DataResult<HttpTransporter> {
    let client = reqwest_async::Client::builder()
        .read_timeout(Duration::from_secs(60))
        .connect_timeout(Duration::from_secs(10))
        .user_agent(concat!("rivet/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|error| io::Error::other(error.without_url()))?;
    Ok(HttpTransporter::new(ReqwestTransport::new(client)))
}

pub(super) fn read_http(url: &url::Url, limit: usize) -> DataResult<Vec<u8>> {
    let runtime = super::storage::runtime()?;
    let transport = http_transport()?;
    retry("read HTTP file into memory", || {
        let request = http::Request::get(url.as_str())
            .header(header::ACCEPT_ENCODING, "identity")
            .body(Buffer::new())
            .map_err(|_| AttemptError {
                error: io::Error::new(io::ErrorKind::InvalidInput, "invalid HTTP download request"),
                retry: false,
                delay: None,
            })?;
        let (parts, body) = runtime
            .block_on(transport.fetch(request))
            .map_err(opendal_attempt)?
            .into_parts();
        if parts.status != StatusCode::OK {
            return Err(status_attempt(parts.status, &parts.headers));
        }
        super::memory::read_limited(
            TransportBody {
                runtime,
                body,
                pending: Buffer::new(),
            },
            limit,
        )
        .map_err(body_attempt)
    })
}

fn download_file<R: Read>(
    context: &str,
    target: &Path,
    partial: &Path,
    hash: bool,
    expected: Option<&str>,
    fetch: impl Fn(HeaderMap) -> Result<FileResponse<R>, AttemptError>,
) -> DataResult<SavedBody> {
    let _lock = super::cache::lock_entry(partial)?;
    fs::create_dir_all(target.parent().unwrap())?;
    retry(context, || {
        let previous = partial_state(partial);
        let mut headers = HeaderMap::new();
        headers.insert(
            header::ACCEPT_ENCODING,
            header::HeaderValue::from_static("identity"),
        );
        if let Some((state, offset)) = &previous {
            headers.insert(
                header::RANGE,
                header::HeaderValue::from_str(&format!("bytes={offset}-")).unwrap(),
            );
            headers.insert(
                header::IF_RANGE,
                header::HeaderValue::from_str(&state.etag).unwrap(),
            );
        }
        let response = fetch(headers)?;
        if !response.status.is_success()
            && !(previous.is_some() && response.status == StatusCode::RANGE_NOT_SATISFIABLE)
        {
            return Err(status_attempt(response.status, &response.headers));
        }
        save(response, target, partial, previous, hash, expected).map_err(body_attempt)
    })
}

struct TransportBody {
    runtime: &'static tokio::runtime::Runtime,
    body: HttpBody,
    pending: Buffer,
}

impl Read for TransportBody {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        if !self.pending.has_remaining() {
            self.pending = self.runtime.block_on(self.body.read()).map_err(|error| {
                let kind = if error.is_temporary() {
                    io::ErrorKind::UnexpectedEof
                } else {
                    io::ErrorKind::Other
                };
                io::Error::new(kind, error)
            })?;
        }
        let count = output.len().min(self.pending.remaining());
        self.pending.copy_to_slice(&mut output[..count]);
        Ok(count)
    }
}

fn opendal_attempt(error: opendal::Error) -> AttemptError {
    AttemptError {
        retry: error.is_temporary(),
        error: io::Error::other(error),
        delay: None,
    }
}

pub(super) fn digest_file(path: &Path, expected_size: u64) -> io::Result<Option<String>> {
    if fs::metadata(path)?.len() != expected_size {
        return Ok(None);
    }
    let mut digest = Sha256::new();
    hash_prefix(path, &mut digest, expected_size)?;
    Ok(Some(hex::encode(digest.finalize())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pruning_leaves_active_partial_and_removes_it_after_unlock() {
        let cache = tempfile::tempdir().unwrap();
        let entry = cache.path().join("a".repeat(64));
        fs::create_dir(&entry).unwrap();
        let body = entry.join("body");
        fs::File::create(&body)
            .unwrap()
            .set_modified(SystemTime::now() - PARTIAL_MAX_AGE - Duration::from_secs(1))
            .unwrap();

        let lock = super::super::cache::lock_entry(&entry).unwrap();
        prune_partials(cache.path()).unwrap();
        assert!(body.is_file());

        drop(lock);
        prune_partials(cache.path()).unwrap();
        assert!(!entry.exists());
    }
}
