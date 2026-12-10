use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use percent_encoding::percent_decode_str;
use reqwest::blocking::Client;
use serde::Deserialize;
use url::Url;
use walkdir::WalkDir;

use super::{DataFiles, archive, cache::clone_or_copy, parse_url, storage, tabular, transfer};
use crate::errors::{DataResult, invalid_argument};
use transfer::{json_body, request};

pub(super) fn git_url(location: &str) -> DataResult<String> {
    let location = if location.contains("://") {
        location.to_owned()
    } else {
        let valid = location.split_once('/').is_some_and(|(owner, repo)| {
            [owner, repo].iter().all(|part| {
                !matches!(*part, "" | "." | "..") && !part.contains(['/', '\\', '?', '#'])
            })
        });
        if !valid {
            return Err(invalid_argument(
                "Git source must be owner/repo or a Git URL",
            ));
        }
        format!("https://github.com/{location}")
    };
    let url = parse_url(&location)?;
    match url.scheme() {
        "file" if url.host().is_none() && url.path().starts_with('/') => Ok(location),
        "https" | "http" | "ssh" | "git" if url.host().is_some() => Ok(location),
        _ => Err(invalid_argument("unsupported Git URL")),
    }
}

pub(super) fn git(url: &str, destination: &Path, revision: Option<&str>) -> DataResult<String> {
    let run = |command: &mut Command| -> DataResult<()> {
        let status = command
            .env(
                "GIT_ALLOW_PROTOCOL",
                if url.starts_with("file:") {
                    "file"
                } else {
                    "http:https:ssh:git"
                },
            )
            .status()?;
        if !status.success() {
            return Err(io::Error::other(format!("git exited with {status}")).into());
        }
        Ok(())
    };
    let checkout = || {
        let mut command = Command::new("git");
        command.arg("-C").arg(destination);
        command
    };
    let head = if let Some(revision) = revision {
        run(Command::new("git").arg("init").arg(destination))?;
        run(checkout().args(["remote", "add", "origin", url]))?;
        run(checkout().args(["fetch", "--depth=1", "--", "origin", revision]))?;
        "FETCH_HEAD"
    } else {
        run(Command::new("git")
            .args(["clone", "--depth=1", "--no-checkout", "--", url])
            .arg(destination))?;
        "HEAD"
    };
    run(checkout().args(["checkout", "--detach", head]))?;
    let commit = checkout()
        .args(["rev-parse", "--verify", "HEAD"])
        .output()?;
    if !commit.status.success() {
        return Err(io::Error::other("git could not resolve the checked-out commit").into());
    }
    let commit = String::from_utf8_lossy(&commit.stdout).trim().to_owned();
    fs::remove_dir_all(destination.join(".git"))?;
    let root = destination.canonicalize()?;
    for entry in WalkDir::new(destination) {
        let entry = entry.map_err(io::Error::from)?;
        if entry.file_type().is_symlink()
            && !entry
                .path()
                .canonicalize()
                .is_ok_and(|path| path.starts_with(&root))
        {
            return Err(invalid_argument(format!(
                "unsafe Git symbolic link: {}",
                entry.path().display()
            )));
        }
    }
    Ok(commit)
}

pub(super) fn client() -> DataResult<Client> {
    Client::builder()
        // The blocking client applies timeout separately to each body read.
        .timeout(Duration::from_secs(60))
        .connect_timeout(Duration::from_secs(10))
        .user_agent(concat!("rivet/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| io::Error::other(err.without_url()).into())
}

pub(super) struct HttpDownload {
    pub artifact: PathBuf,
    pub original: PathBuf,
    pub size: u64,
    pub etag: Option<String>,
    pub sha256: String,
}

pub(super) fn http(
    source: &str,
    destination: &Path,
    extract: bool,
    expected: Option<&str>,
    cached: Option<&super::cache::RawEntry>,
    partials: &Path,
) -> DataResult<HttpDownload> {
    let url = parse_url(source)?;
    let segment = url.path().rsplit('/').next().unwrap_or_default();
    let decoded = percent_decode_str(segment).decode_utf8_lossy();
    let name = decoded
        .rsplit('/')
        .find(|part| !part.is_empty())
        .unwrap_or_default();
    let name = if archive::safe_component(name) {
        name
    } else {
        "download"
    };
    let original = destination.join(name);
    let (size, etag, sha256) = if let Some(cached) = cached {
        let path = cached.http_original().ok_or_else(super::missing_download)?;
        fs::create_dir_all(destination)?;
        // Both views refer to the same immutable cached response. A hard
        // link keeps bytes shared on filesystems without reflink support.
        if fs::hard_link(&path, &original).is_err() {
            clone_or_copy(&path, &original)?;
        }
        (
            fs::metadata(&original)?.len(),
            cached.metadata.etag.clone(),
            cached.metadata.identity().to_owned(),
        )
    } else {
        let result = transfer::download_http(
            &url,
            &format!("download HTTP file {name:?}"),
            &original,
            &partials.join(super::cache_key(&serde_json::json!(["http", source]))),
            expected,
        )?;
        (
            result.size,
            result.etag,
            result.sha256.expect("requested digest"),
        )
    };
    if expected.is_some_and(|expected| !sha256.eq_ignore_ascii_case(expected)) {
        return Err(
            io::Error::new(io::ErrorKind::InvalidData, "HTTP download SHA-256 mismatch").into(),
        );
    }

    let mut result = HttpDownload {
        artifact: original.clone(),
        original,
        size,
        etag,
        sha256,
    };
    if extract {
        let unpacked = destination.with_file_name("unpacked");
        if archive::unpack(&result.original, &unpacked)? {
            let originals = destination.with_file_name("original");
            fs::rename(destination, &originals)?;
            fs::rename(unpacked, destination)?;
            result.original = originals.join(name);
            result.artifact = destination.to_owned();
        }
    }
    Ok(result)
}

#[derive(Deserialize)]
struct RepoInfo {
    sha: String,
}

#[derive(Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    lfs: Option<LfsObject>,
}

#[derive(Deserialize, PartialEq, Eq)]
pub(super) struct LfsObject {
    pub(super) oid: String,
    pub(super) size: u64,
}

pub(super) struct HfSnapshot {
    pub commit: String,
    pub content_sha256: BTreeMap<String, String>,
}

pub(super) fn hf_token() -> Option<String> {
    if std::env::var("HF_HUB_DISABLE_IMPLICIT_TOKEN").is_ok_and(|value| {
        matches!(
            value.to_ascii_uppercase().as_str(),
            "1" | "ON" | "YES" | "TRUE"
        )
    }) {
        return None;
    }
    let clean = |value: String| {
        let value = value.replace(['\r', '\n'], "").trim().to_owned();
        (!value.is_empty()).then_some(value)
    };
    ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
        .into_iter()
        .find_map(|key| std::env::var(key).ok().and_then(clean))
        .or_else(|| {
            let token = std::env::var_os("HF_TOKEN_PATH")
                .map(PathBuf::from)
                .or_else(|| {
                    let home = std::env::var_os("HF_HOME").map(PathBuf::from).or_else(|| {
                        std::env::var_os("XDG_CACHE_HOME")
                            .map(PathBuf::from)
                            .or_else(|| dirs::home_dir().map(|path| path.join(".cache")))
                            .map(|path| path.join("huggingface"))
                    })?;
                    Some(home.join("token"))
                })?;
            fs::read_to_string(token).ok().and_then(clean)
        })
}

pub(super) fn at(endpoint: &Url, parts: &[&str]) -> Url {
    let mut url = endpoint.clone();
    url.path_segments_mut()
        .unwrap()
        .pop_if_empty()
        .extend(parts.iter().copied());
    url
}

pub(super) struct HfRepository {
    pub(super) commit: String,
    pub(super) paths: BTreeMap<PathBuf, Option<LfsObject>>,
    endpoint: Url,
    client: Client,
    token: Option<String>,
}

impl HfRepository {
    pub(super) fn get(&self, url: Url) -> reqwest::blocking::RequestBuilder {
        let request = self.client.get(url);
        match &self.token {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    }

    pub(super) fn file_url(&self, repo: &str, file: &Path) -> Url {
        let mut parts = vec!["datasets"];
        parts.extend(repo.split('/'));
        parts.extend(["resolve", &self.commit]);
        parts.extend(
            file.iter()
                .map(|part| part.to_str().expect("tree paths are UTF-8")),
        );
        at(&self.endpoint, &parts)
    }

    pub(super) fn operator(
        &self,
        repo: &str,
        http_only: bool,
    ) -> DataResult<Option<opendal::blocking::Operator>> {
        Ok(match std::env::var("RIVET_HF_BACKEND").as_deref() {
            Ok("http") => None,
            Err(std::env::VarError::NotPresent) | Ok("opendal") => {
                let mut builder = opendal::services::Hf::default()
                    .repo_type("dataset")
                    .repo_id(repo)
                    .revision(&self.commit)
                    .endpoint(self.endpoint.as_str())
                    .disable_config_load();
                if let Some(token) = &self.token {
                    builder = builder.token(token);
                }
                if http_only
                    || std::env::var_os("HF_HUB_DISABLE_XET").is_some_and(|value| !value.is_empty())
                {
                    builder = builder.download_mode("http");
                }
                Some(storage::blocking_operator(builder)?)
            }
            _ => return Err(invalid_argument("RIVET_HF_BACKEND must be http or opendal")),
        })
    }
}

pub(super) fn inspect_hf(repo: &str, revision: Option<&str>) -> DataResult<HfRepository> {
    let repo: Vec<_> = repo.split('/').collect();
    if repo.len() > 2
        || !repo.iter().all(|part| {
            !matches!(*part, "" | "." | "..")
                && part
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_'))
        })
    {
        return Err(invalid_argument(
            "invalid Hugging Face dataset repository ID",
        ));
    }
    if std::env::var("HF_HUB_OFFLINE").is_ok_and(|value| {
        matches!(
            value.to_ascii_uppercase().as_str(),
            "1" | "ON" | "YES" | "TRUE"
        )
    }) {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "Hugging Face Hub is offline and the dataset is absent from the Rivet cache",
        )
        .into());
    }
    let endpoint = parse_url(
        &std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into()),
    )?;
    if !matches!(endpoint.scheme(), "http" | "https") || endpoint.host().is_none() {
        return Err(invalid_argument("invalid Hugging Face endpoint"));
    }
    let client = client()?;
    let token = hf_token();
    let get = |url: Url| {
        let request = client.get(url);
        match &token {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    };
    let mut api = vec!["api", "datasets"];
    api.extend(&repo);
    let revision = revision.unwrap_or("main");
    let mut info = api.clone();
    info.extend(["revision", revision]);
    let info: RepoInfo = request(
        || get(at(&endpoint, &info)),
        "resolve Hugging Face revision",
        json_body,
    )?;
    if info.sha.len() != 40 || !info.sha.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(io::Error::other("Hugging Face returned an invalid commit hash").into());
    }

    api.extend(["tree", &info.sha]);
    let mut page = at(&endpoint, &api);
    page.query_pairs_mut()
        .append_pair("recursive", "true")
        .append_pair("expand", "false");
    let mut visited = HashSet::new();
    let mut paths = BTreeMap::new();
    loop {
        if !visited.insert(page.clone()) {
            return Err(io::Error::other("Hugging Face returned a repeated tree page").into());
        }
        let (next, entries) = request(
            || get(page.clone()),
            "read Hugging Face repository tree",
            |response| {
                let next = response
                    .headers()
                    .get_all(reqwest::header::LINK)
                    .iter()
                    .filter_map(|value| value.to_str().ok())
                    .flat_map(|value| value.split(','))
                    .find_map(|value| {
                        let (target, params) = value.trim().split_once('>')?;
                        params
                            .split(';')
                            .any(|part| matches!(part.trim(), "rel=\"next\"" | "rel=next"))
                            .then(|| target.strip_prefix('<'))
                            .flatten()
                    })
                    .map(|target| response.url().join(target))
                    .transpose()
                    .map_err(io::Error::other)?;
                let entries: Vec<TreeEntry> = json_body(response)?;
                Ok((next, entries))
            },
        )?;
        for mut entry in entries.into_iter().filter(|entry| entry.kind == "file") {
            if !entry.path.split('/').all(archive::safe_component) {
                return Err(invalid_argument(format!(
                    "unsafe Hugging Face file path: {:?}",
                    entry.path
                )));
            }
            if entry
                .lfs
                .as_ref()
                .is_some_and(|object| !super::valid_key(&object.oid))
            {
                return Err(invalid_argument("invalid Hugging Face LFS object ID"));
            }
            if let Some(object) = &mut entry.lfs {
                object.oid.make_ascii_lowercase();
            }
            match paths.entry(PathBuf::from(entry.path)) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(entry.lfs);
                }
                std::collections::btree_map::Entry::Occupied(slot) if slot.get() == &entry.lfs => {}
                std::collections::btree_map::Entry::Occupied(_) => {
                    return Err(invalid_argument("conflicting Hugging Face tree entries"));
                }
            }
        }
        let Some(next) = next else { break };
        if endpoint.origin() != next.origin() {
            return Err(io::Error::other("Hugging Face tree pagination changed origin").into());
        }
        page = next;
    }
    Ok(HfRepository {
        commit: info.sha,
        paths,
        endpoint,
        client,
        token,
    })
}

pub(super) fn hugging_face(
    repo: &str,
    revision: Option<&str>,
    destination: &Path,
    cache: &Path,
    source_key: &str,
    selection: Option<&DataFiles>,
) -> DataResult<HfSnapshot> {
    let repository = inspect_hf(repo, revision)?;
    let operator = repository.operator(repo, false)?;
    let paths = &repository.paths;
    fs::create_dir(destination)?;
    let candidates: Vec<_> = paths.keys().cloned().collect();
    let files: Vec<_> = if let Some(selection) = selection {
        let groups = tabular::match_selection(&candidates, Path::new(""), selection)?;
        groups
            .into_values()
            .flatten()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        candidates
    };

    let requested_objects: BTreeSet<_> = files
        .iter()
        .filter_map(|path| paths[path].as_ref().map(|object| object.oid.as_str()))
        .collect();

    // Match by relative path within a commit. Across commits only reuse
    // verified LFS content, including files renamed in the new tree.
    let mut existing = BTreeMap::new();
    let mut blobs = BTreeMap::new();
    for entry in fs::read_dir(cache)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() || !entry.file_name().to_str().is_some_and(super::valid_key)
        {
            continue;
        }
        let path = entry.path();
        if !super::cache::RawMetadata::read(&path).is_ok_and(|metadata| {
            metadata.is_some_and(|metadata| {
                metadata.source_key.as_deref() == Some(source_key)
                    && (metadata.revision.as_deref() == Some(&repository.commit)
                        || metadata
                            .content_sha256
                            .values()
                            .any(|hash| requested_objects.contains(hash.as_str())))
            })
        }) {
            continue;
        }
        if let Ok(Some(raw)) = super::cache::RawEntry::read(&path) {
            for (file, _) in &raw.metadata.files {
                if let Ok(relative) = Path::new(file).strip_prefix("data") {
                    if raw.metadata.revision.as_deref() == Some(&repository.commit) {
                        existing.insert(relative.to_owned(), raw.root.join(file));
                    }
                    if let Some(hash) = raw.metadata.content_sha256.get(file)
                        && requested_objects.contains(hash.as_str())
                    {
                        blobs.insert(hash.clone(), raw.root.join(file));
                    }
                }
            }
        }
    }

    let next = AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..files.len().min(4))
            .map(|_| {
                scope.spawn(|| -> DataResult<()> {
                    while !failed.load(Ordering::Relaxed) {
                        let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) else {
                            break;
                        };
                        let target = destination.join(file);
                        let object = paths[file].as_ref();
                        let candidate = existing
                            .get(file)
                            .or_else(|| object.and_then(|object| blobs.get(&object.oid)));
                        if let Some(cached) = candidate
                            && reuse_hf_file(cached, &target, object)?
                        {
                            continue;
                        }
                        let result = if let Some(operator) = &operator {
                            let name = file.to_str().expect("tree paths are UTF-8");
                            storage::copy_object(operator, name, &target, None, object.is_some())
                                .and_then(|(size, digest)| {
                                    if object.is_some_and(|object| {
                                        digest.as_deref() != Some(object.oid.as_str())
                                    }) {
                                        return Err(io::Error::new(
                                            io::ErrorKind::InvalidData,
                                            format!("Hugging Face file {file:?} SHA-256 mismatch"),
                                        )
                                        .into());
                                    }
                                    Ok(size)
                                })
                        } else {
                            let url = repository.file_url(repo, file);
                            let partial = cache
                                .parent()
                                .unwrap()
                                .join(".partials")
                                .join(super::cache_key(&serde_json::json!(["hf", url.as_str()])));
                            transfer::download(
                                || repository.get(url.clone()),
                                &format!("download Hugging Face file {file:?}"),
                                &target,
                                &partial,
                                object.is_some(),
                                object.map(|object| object.oid.as_str()),
                            )
                            .map(|body| body.size)
                        };
                        match result {
                            Ok(size) if object.is_some_and(|object| object.size != size) => {
                                failed.store(true, Ordering::Relaxed);
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("Hugging Face file {file:?} differs from its LFS size"),
                                )
                                .into());
                            }
                            Ok(_) => {}
                            Err(error) => {
                                failed.store(true, Ordering::Relaxed);
                                return Err(error);
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for worker in workers {
            worker
                .join()
                .map_err(|_| io::Error::other("Hugging Face download worker panicked"))??;
        }
        Ok::<_, crate::errors::DataError>(())
    })?;
    let content_sha256 = files
        .into_iter()
        .filter_map(|file| {
            paths[&file].as_ref().map(|object| {
                (
                    Path::new("data").join(file).to_string_lossy().into_owned(),
                    object.oid.clone(),
                )
            })
        })
        .collect();
    Ok(HfSnapshot {
        commit: repository.commit,
        content_sha256,
    })
}

fn reuse_hf_file(source: &Path, target: &Path, object: Option<&LfsObject>) -> DataResult<bool> {
    fs::create_dir_all(target.parent().unwrap())?;
    match clone_or_copy(source, target) {
        Ok(()) => {
            let Some(object) = object else {
                return Ok(true);
            };
            if transfer::digest_file(target, object.size)?
                .is_some_and(|digest| digest == object.oid)
            {
                return Ok(true);
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    if target.exists() {
        fs::remove_file(target)?;
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    #[test]
    fn slow_progressing_body_can_exceed_the_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&socket);
            loop {
                let mut header = String::new();
                if reader.read_line(&mut header).unwrap() == 0 || header == "\r\n" {
                    break;
                }
            }
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\n1")
                .unwrap();
            for byte in b"23456" {
                std::thread::sleep(Duration::from_millis(80));
                socket.write_all(&[*byte]).unwrap();
            }
        });
        let client = Client::builder()
            .timeout(Duration::from_millis(300))
            .build()
            .unwrap();
        let bytes = request(
            || client.get(&url),
            "test response",
            |mut response| {
                let mut bytes = Vec::new();
                response.read_to_end(&mut bytes)?;
                Ok(bytes)
            },
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(bytes, b"123456");
    }
}
