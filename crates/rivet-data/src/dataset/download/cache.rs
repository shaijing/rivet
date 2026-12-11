//! Validation and publication primitives shared by download and catalog.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{cache_key, relative_path, valid_key};
use crate::dataset::DatasetManifest;
use crate::errors::{DataError, DataResult};

const METADATA: &str = "download.json";
pub(super) const PREPARED_FILES: &str = "prepared-files.json";

#[derive(Debug, Serialize, Deserialize)]
pub(in crate::dataset) struct RawMetadata {
    pub version: u32,
    pub provider: String,
    pub source: Option<String>,
    pub source_key: Option<String>,
    pub requested_revision: Option<String>,
    pub revision: Option<String>,
    pub etag: Option<String>,
    pub sha256: Option<String>,
    pub snapshot_sha256: Option<String>,
    pub files: Vec<(String, u64)>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub content_sha256: BTreeMap<String, String>,
}

impl RawMetadata {
    pub(super) fn read(entry: &Path) -> DataResult<Option<Self>> {
        if !entry_exists(entry)? {
            return Ok(None);
        }
        let root = entry_root(entry)?;
        let Some(metadata) = read_metadata::<Self>(&root, METADATA)? else {
            return Ok(None);
        };
        if metadata.version != 1 {
            return Err(corrupt(entry, "unsupported download metadata version"));
        }
        let snapshot = metadata.snapshot_sha256.as_deref().is_some_and(valid_key);
        let valid = match metadata.provider.as_str() {
            "http" => {
                (metadata.sha256.as_deref().is_some_and(valid_key) || snapshot)
                    && !metadata.files.is_empty()
            }
            "git" | "hf" => {
                snapshot
                    || metadata.revision.as_deref().is_some_and(|commit| {
                        matches!(commit.len(), 40 | 64)
                            && commit.bytes().all(|byte| byte.is_ascii_hexdigit())
                    })
            }
            "torch" | "file" | "s3" | "memory" => snapshot,
            _ => false,
        };
        if !valid
            || metadata
                .source_key
                .as_deref()
                .is_some_and(|key| !valid_key(key))
        {
            return Err(corrupt(entry, "invalid download identity"));
        }
        Ok(Some(metadata))
    }

    pub(super) fn write(&self, entry: &Path) -> DataResult<()> {
        serde_json::to_writer(File::create(entry.join(METADATA))?, self)
            .map_err(io::Error::other)?;
        Ok(())
    }

    pub(super) fn identity(&self) -> &str {
        // HTTP identity is the content digest, even when an ETag is available.
        self.revision
            .as_deref()
            .or(self.sha256.as_deref())
            .or(self.snapshot_sha256.as_deref())
            .expect("validated download metadata has an identity")
    }
}

pub(in crate::dataset) fn corrupt(entry: &Path, reason: impl std::fmt::Display) -> DataError {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("corrupt dataset cache entry {}: {reason}", entry.display()),
    )
    .into()
}

pub(in crate::dataset) fn is_corrupt(error: &DataError) -> bool {
    matches!(error, DataError::Io(err) if err.kind() == io::ErrorKind::InvalidData)
}

fn structural_error(entry: &Path, error: DataError) -> DataError {
    match error {
        DataError::Io(ref err)
            if !matches!(
                err.kind(),
                io::ErrorKind::NotFound
                    | io::ErrorKind::InvalidData
                    | io::ErrorKind::NotADirectory
                    | io::ErrorKind::IsADirectory
            ) =>
        {
            error
        }
        _ => corrupt(entry, error),
    }
}

fn contained_path(root: &Path, path: &Path) -> DataResult<PathBuf> {
    let resolved = path
        .canonicalize()
        .map_err(|err| structural_error(root, err.into()))?;
    if !resolved.starts_with(root) || resolved == root {
        return Err(corrupt(root, "artifact path leaves the entry"));
    }
    Ok(resolved)
}

fn read_metadata<T: serde::de::DeserializeOwned>(root: &Path, name: &str) -> DataResult<Option<T>> {
    let path = root.join(name);
    if !entry_exists(&path)? {
        return Ok(None);
    }
    let path = contained_path(root, &path)?;
    let bytes = fs::read(path).map_err(|err| structural_error(root, err.into()))?;
    Ok(Some(
        serde_json::from_slice(&bytes).map_err(|err| corrupt(root, err))?,
    ))
}

fn validate_inventory(root: &Path, files: &[(String, u64)]) -> DataResult<()> {
    for (relative, size) in files {
        let relative = relative_path(relative).map_err(|err| corrupt(root, err))?;
        let path = contained_path(root, &root.join(relative))?;
        let file = fs::metadata(path).map_err(|err| structural_error(root, err.into()))?;
        if !file.is_file() || file.len() != *size {
            return Err(corrupt(
                root,
                format!(
                    "cached file {} differs from its recorded size",
                    relative.display()
                ),
            ));
        }
    }
    Ok(())
}

pub(super) fn relative_file(root: &Path, path: &Path) -> DataResult<String> {
    path.strip_prefix(root)
        .ok()
        .and_then(Path::to_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            crate::errors::invalid_argument(
                "cache entries require UTF-8 paths inside the staging directory",
            )
        })
}

pub(super) fn inventory(
    root: &Path,
    source: &Path,
    files: &mut Vec<(String, u64)>,
) -> DataResult<()> {
    for file in walkdir::WalkDir::new(source).sort_by_file_name() {
        let file = file.map_err(io::Error::from)?;
        if file.file_type().is_file()
            && let Some(relative) = file.path().strip_prefix(root).ok().and_then(Path::to_str)
        {
            // Git trees can contain non-UTF-8 names. Keep the checkout readable
            // even when a path cannot be represented in the JSON inventory.
            files.push((
                relative.to_owned(),
                file.metadata().map_err(io::Error::from)?.len(),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_prepared_inventory(root: &Path) -> DataResult<bool> {
    let Some(files) = read_metadata::<Vec<(String, u64)>>(root, PREPARED_FILES)? else {
        return Ok(false);
    };
    validate_inventory(root, &files)?;
    Ok(true)
}

pub(super) fn write_prepared_inventory(root: &Path) -> DataResult<()> {
    let mut files = Vec::new();
    inventory(root, root, &mut files)?;
    serde_json::to_writer(File::create(root.join(PREPARED_FILES))?, &files)
        .map_err(io::Error::other)?;
    Ok(())
}

pub(in crate::dataset) struct RawEntry {
    pub root: PathBuf,
    pub path: PathBuf,
    pub metadata: RawMetadata,
}

impl RawEntry {
    pub(in crate::dataset) fn read(entry: &Path) -> DataResult<Option<Self>> {
        if !entry_exists(entry)? {
            return Ok(None);
        }
        let root = entry_root(entry)?;
        let marker = contained_path(&root, &root.join("artifact"))?;
        let artifact =
            fs::read_to_string(marker).map_err(|err| structural_error(entry, err.into()))?;
        let relative = relative_path(&artifact).map_err(|err| corrupt(entry, err))?;
        let path = root.join(relative);
        let resolved = contained_path(&root, &path)?;
        if !(resolved.is_file() || resolved.is_dir()) {
            return Err(corrupt(entry, "artifact has an unsupported type"));
        }
        let metadata =
            RawMetadata::read(&root)?.ok_or_else(|| corrupt(entry, "missing download.json"))?;
        validate_inventory(&root, &metadata.files)?;
        Ok(Some(Self {
            root,
            path,
            metadata,
        }))
    }

    pub(super) fn http_original(&self) -> Option<PathBuf> {
        if self.metadata.provider != "http" {
            return None;
        }
        if self.path.is_file() {
            return Some(self.path.clone());
        }
        let (relative, _) = self.metadata.files.first()?;
        let original = self.root.join(relative_path(relative).ok()?);
        (original.starts_with(self.root.join("original")) && original.is_file()).then_some(original)
    }

    pub(super) fn verify_http(&self, expected: Option<&str>, verify: bool) -> DataResult<()> {
        if expected.is_none() && !verify {
            return Ok(());
        }
        let recorded = self.metadata.sha256.as_deref();
        let expected = expected.or(recorded).ok_or_else(|| {
            crate::errors::invalid_argument(
                "this cached download has no SHA-256; supply sha256 or refresh it online",
            )
        })?;
        let original = self.http_original().ok_or_else(|| {
            crate::errors::invalid_argument(
                "the cached snapshot is missing its original HTTP response; refresh it to verify",
            )
        })?;
        let original = contained_path(&self.root, &original)?;
        let mut reader = BufReader::new(File::open(original)?);
        let mut digest = Sha256::new();
        loop {
            let bytes = reader.fill_buf()?;
            if bytes.is_empty() {
                break;
            }
            digest.update(bytes);
            let length = bytes.len();
            reader.consume(length);
        }
        let actual = hex::encode(digest.finalize());
        if !actual.eq_ignore_ascii_case(expected)
            || recorded.is_some_and(|recorded| !actual.eq_ignore_ascii_case(recorded))
        {
            return Err(corrupt(&self.path, "SHA-256 mismatch"));
        }
        Ok(())
    }
}

pub(in crate::dataset) fn entry_exists(entry: &Path) -> io::Result<bool> {
    match entry.symlink_metadata() {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

fn entry_root(entry: &Path) -> DataResult<PathBuf> {
    if !entry.symlink_metadata()?.is_dir() {
        return Err(corrupt(entry, "the entry is not a directory"));
    }
    Ok(entry.canonicalize()?)
}

pub(in crate::dataset) fn prepared_manifest(entry: &Path) -> DataResult<Option<DatasetManifest>> {
    if !entry_exists(entry)? {
        return Ok(None);
    }
    let root = entry_root(entry)?;
    let path = crate::dataset::manifest_path(&root)
        .ok_or_else(|| corrupt(entry, "missing dataset manifest"))?;
    let path = contained_path(&root, &path)?;
    let manifest = DatasetManifest::load(path).map_err(|err| structural_error(entry, err))?;
    for (name, split) in &manifest.splits {
        let path = manifest
            .split_path(&root, name, split)
            .map_err(|err| structural_error(entry, err))?;
        let resolved = contained_path(&root, &path)?;
        let metadata = fs::metadata(resolved).map_err(|err| structural_error(entry, err.into()))?;
        if metadata.is_file() {
            if split.size_bytes.is_some_and(|size| size != metadata.len()) {
                return Err(corrupt(entry, "prepared split size differs from manifest"));
            }
        } else if !(metadata.is_dir() && path.extension().is_some_and(|ext| ext == "lance")) {
            return Err(corrupt(entry, "unsupported prepared split type"));
        }
    }
    validate_prepared_inventory(&root)?;
    Ok(Some(manifest))
}

pub(super) fn open_entry_lock(entry: &Path) -> DataResult<File> {
    let parent = super::parent_dir(entry)?;
    fs::create_dir_all(parent)?;
    let parent = parent.canonicalize()?;
    let locks = parent.parent().unwrap_or(&parent).join(".locks");
    fs::create_dir_all(&locks)?;
    let name = cache_key(&json!([
        parent,
        entry.file_name().and_then(|name| name.to_str())
    ]));
    Ok(OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(locks.join(name))?)
}

pub(in crate::dataset) fn lock_entry(entry: &Path) -> DataResult<File> {
    let lock = open_entry_lock(entry)?;
    lock.lock()?;
    Ok(lock)
}

pub(in crate::dataset) fn detach_entry(entry: &Path) -> io::Result<bool> {
    let temp = tempfile::Builder::new()
        .prefix(".discard-")
        .tempdir_in(super::parent_dir(entry)?)?;
    match fs::rename(entry, temp.path().join("entry")) {
        Ok(()) => {
            temp.close()?;
            Ok(true)
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

/// Clone cached bytes when the filesystem supports copy-on-write.
pub(super) fn clone_or_copy(source: &Path, target: &Path) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let input = File::open(source)?;
        let output = File::create_new(target)?;
        if rustix::fs::ioctl_ficlone(&output, &input).is_ok() {
            return Ok(());
        }
        drop(output);
    }
    fs::copy(source, target)?;
    Ok(())
}
