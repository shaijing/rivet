use std::collections::BTreeSet;
use std::io;
use std::path::Path;

use http::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use reqwest::StatusCode;
use reqwest::blocking::{RequestBuilder, Response};
use serde::Deserialize;
use serde_json::json;
use xet::xet_session::{Sha256Policy, XetSessionBuilder};

use crate::dataset::DataFiles;
use crate::dataset::network::blocking_client;
use crate::dataset::publish::parquet::{HubSharding, prepare_splits, shard_split};
use crate::dataset::remote::{self, parse_url};
use crate::errors::{DataResult, invalid_argument};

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
    let client = blocking_client()?;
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
    use crate::dataset::publish::hub::*;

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
