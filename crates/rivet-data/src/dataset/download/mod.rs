//! Download remote datasets into the Rivet cache.

mod archive;
pub(super) mod cache;
mod memory;
mod publish;
mod publish_image_folder;
mod remote;
mod storage;
pub(super) mod tabular;
mod transfer;
mod upload;

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use url::Url;

pub use memory::load_remote_arrow_into_memory;
pub use publish::{
    HubPublishOptions, HubSharding, prepare_hub_dataset, prepare_hub_dataset_with_sharding,
    push_to_hub,
};
pub use upload::upload_dataset;

use cache::{
    RawEntry, RawMetadata, detach_entry, inventory, is_corrupt, lock_entry, prepared_manifest,
    relative_file, write_prepared_inventory,
};
use tabular::PreparationSource;

use super::{DatasetManifest, PreparedFormat, manifest_path};
use crate::errors::{DataResult, invalid_argument};

#[derive(Debug, Clone, Default)]
pub struct DownloadOptions {
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub offline: bool,
    /// Resolve the remote source again and publish a new cached version if it changed.
    pub refresh: bool,
    /// Expected SHA-256 of the HTTP response before archive extraction.
    pub sha256: Option<String>,
    /// Recompute the SHA-256 of a cached HTTP response.
    pub verify: bool,
    /// Keep the original HTTP response even when it is an archive.
    pub keep_archive: bool,
    pub format: DownloadFormat,
    pub data_files: Option<DataFiles>,
    pub json_columns: Option<Vec<String>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DownloadFormat {
    #[default]
    Raw,
    Lance,
    Arrow,
    ArrowStream,
}

impl DownloadFormat {
    pub fn prepared(self) -> Option<PreparedFormat> {
        match self {
            Self::Raw => None,
            Self::Arrow => Some(PreparedFormat::ArrowIpcFile),
            Self::ArrowStream => Some(PreparedFormat::ArrowIpcStream),
            Self::Lance => Some(PreparedFormat::Lance),
        }
    }
}

impl std::str::FromStr for DownloadFormat {
    type Err = crate::errors::DataError;

    fn from_str(value: &str) -> DataResult<Self> {
        if value == "raw" {
            return Ok(Self::Raw);
        }
        Ok(match value.parse::<PreparedFormat>()? {
            PreparedFormat::ArrowIpcFile => Self::Arrow,
            PreparedFormat::ArrowIpcStream => Self::ArrowStream,
            PreparedFormat::Lance => Self::Lance,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataFiles {
    File(String),
    Splits(BTreeMap<String, Vec<String>>),
}

/// Optional integration for datasets whose native layout is produced by torchvision.
pub trait TorchDatasetProvider {
    fn download(&self, location: &str, destination: &Path) -> DataResult<()>;

    /// Write a Lance bundle to the supplied staging path.
    fn convert(&self, location: &str, raw: &Path, destination: &Path) -> DataResult<()>;

    /// Write an Arrow IPC File bundle to the supplied staging path.
    fn convert_arrow(&self, location: &str, raw: &Path, destination: &Path) -> DataResult<()> {
        self.convert_via_lance(location, raw, destination, PreparedFormat::ArrowIpcFile)
    }

    /// Write a bundle in the selected format.
    fn convert_prepared(
        &self,
        location: &str,
        raw: &Path,
        destination: &Path,
        format: PreparedFormat,
    ) -> DataResult<()> {
        match format {
            PreparedFormat::Lance => self.convert(location, raw, destination),
            PreparedFormat::ArrowIpcFile => self.convert_arrow(location, raw, destination),
            PreparedFormat::ArrowIpcStream => {
                self.convert_via_lance(location, raw, destination, format)
            }
        }
    }

    #[doc(hidden)]
    fn convert_via_lance(
        &self,
        location: &str,
        raw: &Path,
        destination: &Path,
        format: PreparedFormat,
    ) -> DataResult<()> {
        PreparedFormat::Lance.ensure_available()?;
        let native = tempfile::tempdir_in(destination.parent().unwrap())?;
        let bundle = native.path().join("bundle");
        self.convert(location, raw, &bundle)?;
        tabular::convert_bundle(&bundle, destination, "torchvision", format, true)
    }
}

pub fn dataset_cache_dir() -> DataResult<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| dirs::home_dir().map(|path| path.join(".cache")))
        .ok_or_else(|| io::Error::other("cannot determine the dataset cache directory"))?;
    Ok(base.join("rivet/datasets"))
}

pub(in crate::dataset) fn download_cache_for(cache: &Path) -> PathBuf {
    if let Ok(default) = dataset_cache_dir()
        && (default == cache || default.canonicalize().is_ok_and(|path| path == cache))
    {
        return default.with_file_name("downloads");
    }
    cache.join("downloads")
}

fn dataset_cache_for_download(raw_root: &Path, override_root: Option<&Path>) -> Option<PathBuf> {
    if let Some(cache) = override_root
        && let Ok(cache) = std::path::absolute(cache)
        && download_cache_for(&cache)
            .canonicalize()
            .is_ok_and(|root| root == raw_root)
    {
        return Some(cache);
    }
    if let Ok(default) = dataset_cache_dir()
        && download_cache_for(&default)
            .canonicalize()
            .is_ok_and(|root| root == raw_root)
    {
        return Some(default);
    }
    if raw_root.file_name().is_some_and(|part| part == "downloads")
        && let Some(parent) = raw_root.parent()
    {
        return Some(parent.to_owned());
    }
    None
}

enum DownloadSource<'a> {
    Http(&'a str),
    HuggingFace(&'a str),
    Git(String),
    Torch(&'a str),
    Directory {
        uri: &'a str,
        directory: storage::DirectorySource,
    },
}

impl<'a> DownloadSource<'a> {
    fn parse(source: &'a str) -> DataResult<Self> {
        let (scheme, location) = split_download_source(source).ok_or_else(|| {
            invalid_argument(
                "dataset source must use hf:, git:, github:, torch:, http://, https://, file://, or s3://",
            )
        })?;
        Ok(match scheme {
            "http" | "https" => Self::Http(source),
            "hf" => Self::HuggingFace(location),
            "git" | "github" => Self::Git(remote::git_url(location)?),
            "torch" => Self::Torch(location),
            "file" | "s3" => Self::Directory {
                uri: source,
                directory: storage::DirectorySource::parse(source)?,
            },
            _ => unreachable!("recognized dataset source scheme"),
        })
    }

    fn provider(&self) -> &'static str {
        match self {
            Self::Http(_) => "http",
            Self::HuggingFace(_) => "hf",
            Self::Git(_) => "git",
            Self::Torch(_) => "torch",
            Self::Directory { directory, .. } => directory.provider(),
        }
    }

    fn location(&self) -> &str {
        match self {
            Self::Http(url) | Self::HuggingFace(url) | Self::Torch(url) => url,
            Self::Git(url) => url,
            Self::Directory { uri, .. } => uri,
        }
    }

    fn name(&self) -> &str {
        if let Self::Directory { directory, .. } = self {
            return directory.name();
        }
        let name = self
            .location()
            .split(['?', '#'])
            .next()
            .unwrap_or_default()
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or_default();
        name.strip_suffix(".git").unwrap_or(name)
    }

    fn source_key(&self, extract: bool) -> String {
        match self {
            Self::Directory { directory, .. } => directory.cache_key(),
            _ => cache_key(&json!([self.location(), extract])),
        }
    }
}

fn split_download_source(source: &str) -> Option<(&str, &str)> {
    let (scheme, location) = source.split_once(':')?;
    match scheme {
        "hf" | "git" | "github" | "torch" => Some((scheme, location)),
        "http" | "https" | "file" | "s3" if location.starts_with("//") => Some((scheme, location)),
        _ => None,
    }
}

pub fn is_remote_dataset(source: &str) -> bool {
    split_download_source(source).is_some()
}

/// Download an HF snapshot, Git checkout, HTTP artifact, or storage directory.
///
/// Async callers should run this blocking API on a blocking thread.
pub fn download_dataset(source: &str, options: &DownloadOptions) -> DataResult<PathBuf> {
    download_dataset_with_torch(source, options, None)
}

/// As [`download_dataset`], with an optional provider for `torch:` cache misses.
pub fn download_dataset_with_torch(
    source: &str,
    options: &DownloadOptions,
    torch: Option<&dyn TorchDatasetProvider>,
) -> DataResult<PathBuf> {
    download_with_preparation(source, options, torch, PreparationSource::Download)
}

/// Cache a named snapshot of an existing OpenDAL Memory operator.
///
/// A name identifies one source within a cache directory. Use a different name
/// for unrelated data and set `refresh` to capture changes to the same source.
/// Async callers should run this blocking API on a blocking thread.
pub fn download_memory_dataset(
    name: &str,
    operator: &opendal::Operator,
    options: &DownloadOptions,
) -> DataResult<PathBuf> {
    if !archive::safe_component(name) || name.trim().is_empty() {
        return Err(invalid_argument("expected a nonempty memory dataset name"));
    }
    if operator.info().scheme() != opendal::services::MEMORY_SCHEME {
        return Err(invalid_argument("expected an OpenDAL Memory operator"));
    }
    let mut uri = parse_url("memory:///")?;
    uri.path_segments_mut().unwrap().pop_if_empty().push(name);
    download_source_with_preparation(
        DownloadSource::Directory {
            uri: uri.as_str(),
            directory: storage::DirectorySource::Memory {
                name: name.to_owned(),
                operator: operator.clone(),
            },
        },
        options,
        None,
        PreparationSource::Download,
    )
}

/// Prepare a remote dataset for loading, reusing an existing compatible bundle.
pub fn prepare_remote_dataset(
    source: &str,
    options: &DownloadOptions,
    torch: Option<&dyn TorchDatasetProvider>,
) -> DataResult<PathBuf> {
    download_with_preparation(source, options, torch, PreparationSource::RemoteLoad)
}

fn download_with_preparation(
    source: &str,
    options: &DownloadOptions,
    torch: Option<&dyn TorchDatasetProvider>,
    preparation: PreparationSource,
) -> DataResult<PathBuf> {
    download_source_with_preparation(DownloadSource::parse(source)?, options, torch, preparation)
}

fn download_source_with_preparation(
    source: DownloadSource<'_>,
    options: &DownloadOptions,
    torch: Option<&dyn TorchDatasetProvider>,
    preparation: PreparationSource,
) -> DataResult<PathBuf> {
    if options.format == DownloadFormat::Raw
        && (options.data_files.is_some() || options.json_columns.is_some())
    {
        return Err(invalid_argument(
            "data_files and json_columns require a prepared format",
        ));
    }
    if let Some(format) = options.format.prepared() {
        format.ensure_available()?;
        tabular::validate_options(options)?;
    }
    let revision = options.revision.as_deref();
    if options.offline && options.refresh {
        return Err(invalid_argument("refresh requires online access"));
    }
    if options.refresh && matches!(source, DownloadSource::Torch(_)) {
        return Err(invalid_argument(
            "refresh is unavailable for torchvision sources",
        ));
    }
    if (options.sha256.is_some() || options.verify) && !matches!(source, DownloadSource::Http(_)) {
        return Err(invalid_argument("sha256 and verify require an HTTP source"));
    }
    if options
        .sha256
        .as_deref()
        .is_some_and(|value| !valid_key(value))
    {
        return Err(invalid_argument(
            "sha256 must contain 64 hexadecimal digits",
        ));
    }
    if revision == Some("")
        || (revision.is_some()
            && !matches!(
                source,
                DownloadSource::Git(_) | DownloadSource::HuggingFace(_)
            ))
    {
        return Err(invalid_argument(
            "revision must be a nonempty Git or Hugging Face reference",
        ));
    }
    let cache = match &options.cache_dir {
        Some(path) => std::path::absolute(path)?,
        None => dataset_cache_dir()?,
    };

    let provider = source.provider();
    let parent = download_cache_for(&cache).join(provider);
    let raw = match &source {
        DownloadSource::Torch(location) => return download_torch(location, options, &cache, torch),
        DownloadSource::Http(location) => fetch_http(
            &parent,
            location,
            !options.keep_archive || options.format.prepared().is_some(),
            options,
        )?,
        DownloadSource::HuggingFace(location) if options.data_files.is_some() => {
            let selection = options.data_files.as_ref();
            let partial = remote_key(location, revision, false, selection);
            let cached = if options.refresh {
                None
            } else {
                let source_key = source.source_key(false);
                match cached_remote(&parent, &partial, &source_key, options)? {
                    Some(raw) => Some(raw),
                    None => {
                        let key = remote_key(location, revision, false, None);
                        cached_remote(&parent, &key, &source_key, options)?
                    }
                }
            };
            match cached {
                Some(raw) => raw,
                None => fetch_remote(&parent, &partial, &source, false, options, None, selection)?,
            }
        }
        _ => {
            let key = match &source {
                DownloadSource::Directory { .. } => source.source_key(false),
                _ => remote_key(source.location(), revision, false, None),
            };
            fetch_remote(&parent, &key, &source, false, options, None, None)?
        }
    };
    let Some(format) = options.format.prepared() else {
        return Ok(raw.path);
    };
    let source_key = raw_source_key(provider, &raw);
    tabular::derive(
        &cache,
        source.name(),
        &source_key,
        options,
        format,
        preparation,
        &raw.path,
    )
}

/// Prepare a path previously returned by a raw download. Other local paths
/// are left to the caller's local dataset reader.
pub fn prepare_downloaded_path(
    path: &Path,
    options: &DownloadOptions,
    torch: Option<&dyn TorchDatasetProvider>,
) -> DataResult<Option<PathBuf>> {
    let format = options
        .format
        .prepared()
        .unwrap_or(PreparedFormat::ArrowIpcFile);
    format.ensure_available()?;
    let path = match path.canonicalize() {
        Ok(path) => path,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    for entry in path.ancestors() {
        let Some(parent) = entry.parent() else { break };
        let Some(key) = entry.file_name().and_then(|part| part.to_str()) else {
            continue;
        };
        if key.len() != 64 || !key.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            continue;
        }
        let provider = parent
            .file_name()
            .and_then(|part| part.to_str())
            .unwrap_or_default();
        let is_torch = parent
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|part| part == "torch");
        if !is_torch && !matches!(provider, "hf" | "git" | "http" | "file" | "s3" | "memory") {
            continue;
        }
        let Some(raw) = RawEntry::read(entry)? else {
            continue;
        };
        if raw.path != path && raw.http_original().as_ref() != Some(&path) {
            continue;
        }
        let mut options = options.clone();
        if options.format == DownloadFormat::Raw {
            options.format = DownloadFormat::Arrow;
        }
        let raw_root = if is_torch {
            parent.parent().and_then(Path::parent).unwrap()
        } else {
            parent.parent().unwrap()
        };
        let Some(cache) = dataset_cache_for_download(raw_root, options.cache_dir.as_deref()) else {
            return Ok(None);
        };
        if is_torch {
            let location = fs::read_to_string(entry.join("torch-location"))?;
            options.offline = true;
            return download_torch(&location, &options, &cache, torch).map(Some);
        }
        let name = fs::read_to_string(entry.join("dataset-name")).unwrap_or_else(|_| {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        });
        return tabular::derive(
            &cache,
            name.rsplit('/').next().unwrap_or(&name),
            &raw_source_key(provider, &raw),
            &options,
            format,
            PreparationSource::RemoteLoad,
            &raw.path,
        )
        .map(Some);
    }
    Ok(None)
}

/// Reuse matching local storage or derive a cached bundle in the requested format.
pub fn prepare_local_dataset(path: &Path, options: &DownloadOptions) -> DataResult<PathBuf> {
    let format = options
        .format
        .prepared()
        .ok_or_else(|| invalid_argument("a prepared format is required to load a dataset"))?;
    format.ensure_available()?;
    let path = path.canonicalize()?;
    let manifest = if options.data_files.is_none() {
        manifest_path(&path)
            .map(DatasetManifest::load)
            .transpose()?
    } else {
        None
    };
    let split_paths = manifest
        .as_ref()
        .map(|manifest| {
            manifest
                .splits
                .iter()
                .map(|(name, split)| manifest.split_path(&path, name, split))
                .collect::<DataResult<Vec<_>>>()
        })
        .transpose()?;
    if options.data_files.is_none() && options.json_columns.is_none() {
        if let Some(splits) = &split_paths {
            let mut matches = true;
            for split in splits {
                matches &= tabular::matches_format(split, format)?;
            }
            if matches {
                return Ok(path);
            }
        } else if tabular::matches_format(&path, format)?
            || (format == PreparedFormat::Lance && tabular::is_lance_split_root(&path)?)
        {
            return Ok(path);
        }
    }

    let cache = match &options.cache_dir {
        Some(path) => std::path::absolute(path)?,
        None => dataset_cache_dir()?,
    };
    fs::create_dir_all(&cache)?;
    let cache = cache.canonicalize()?;
    // Keep derived output outside the source walk, including when cache_dir
    // is the source directory itself.
    let output_cache = cache.join(".local-prepared");
    let groups = options
        .data_files
        .as_ref()
        .map(|selection| {
            let base = if path.is_dir() {
                &path
            } else {
                path.parent().unwrap()
            };
            tabular::select_files(&path, base, Some(selection), Some(&output_cache))
        })
        .transpose()?;
    let mut entries = Vec::new();
    if groups.is_none()
        && let Some(manifest) = manifest_path(&path)
    {
        entries.push(json!([manifest, fs::read_to_string(&manifest)?]));
    }
    let mut record = |file: &Path| -> DataResult<()> {
        let metadata = fs::metadata(file)?;
        entries.push(json!([file, metadata.len(), metadata.modified()?]));
        Ok(())
    };
    if let Some(groups) = &groups {
        for file in groups
            .values()
            .flatten()
            .collect::<std::collections::BTreeSet<_>>()
        {
            record(file)?;
        }
    } else {
        let inputs = split_paths.unwrap_or_else(|| vec![path.clone()]);
        for input in inputs {
            for entry in walkdir::WalkDir::new(input.canonicalize()?)
                .sort_by_file_name()
                .into_iter()
                .filter_entry(|entry| entry.path() != output_cache)
            {
                let entry = entry.map_err(io::Error::from)?;
                if !entry.file_type().is_dir() {
                    record(entry.path())?;
                }
            }
        }
    }
    let key = cache_key(&json!([path, entries]));
    let name = path
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("dataset");
    tabular::derive(
        &output_cache,
        name,
        &key,
        options,
        format,
        PreparationSource::Local(groups),
        &path,
    )
}

fn download_torch(
    location: &str,
    options: &DownloadOptions,
    cache: &Path,
    torch: Option<&dyn TorchDatasetProvider>,
) -> DataResult<PathBuf> {
    let location_without_prefix = location.strip_prefix("//").unwrap_or(location);
    let (name, query) = location_without_prefix
        .split_once('?')
        .unwrap_or((location_without_prefix, ""));
    fn identifier(value: &str) -> bool {
        value.starts_with(|c: char| c.is_ascii_alphabetic())
            && value
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_')
    }
    if !identifier(name) {
        return Err(invalid_argument(
            "torch: requires a torchvision dataset class name",
        ));
    }
    let name = name.to_ascii_lowercase();
    if !query.is_empty() && query.split('&').any(|pair| !pair.contains('=')) {
        return Err(invalid_argument("invalid torchvision query"));
    }
    let mut kwargs = BTreeMap::new();
    for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
        if !identifier(&key)
            || matches!(
                &*key,
                "root" | "download" | "transform" | "target_transform" | "transforms" | "loader"
            )
            || kwargs.contains_key(&key)
        {
            return Err(invalid_argument(format!(
                "invalid or repeated torchvision option: {key:?}"
            )));
        }
        kwargs.insert(key, value);
    }
    let key = cache_key(&json!(kwargs));
    let entry = download_cache_for(cache)
        .join("torch")
        .join(&name)
        .join(&key);
    let require_torch =
        || torch.ok_or_else(|| invalid_argument("torch: requires a torchvision dataset provider"));
    let raw = || {
        download_raw(&entry, options.offline, "", |payload| {
            let provider = require_torch()?;
            fs::create_dir(payload)?;
            provider.download(location, payload)?;
            let staging = payload.parent().unwrap();
            let mut files = Vec::new();
            inventory(staging, payload, &mut files)?;
            RawMetadata {
                version: 1,
                provider: "torch".into(),
                source: Some(format!("torch:{location}")),
                source_key: Some(key.clone()),
                requested_revision: None,
                revision: None,
                etag: None,
                sha256: None,
                snapshot_sha256: Some(cache_key(&json!(files))),
                files,
                content_sha256: BTreeMap::new(),
            }
            .write(staging)?;
            fs::write(staging.join("torch-location"), location)?;
            Ok(payload.to_owned())
        })
    };

    let Some(format) = options.format.prepared() else {
        return raw();
    };
    if options.data_files.is_some() || options.json_columns.is_some() {
        return Err(invalid_argument(
            "torch: selects data with torchvision constructor options",
        ));
    }
    if !matches!(
        name.as_str(),
        "cifar10"
            | "cifar100"
            | "mnist"
            | "fashionmnist"
            | "kmnist"
            | "emnist"
            | "usps"
            | "svhn"
            | "stl10"
    ) {
        return Err(invalid_argument(format!(
            "conversion is unavailable for torchvision dataset {name:?}"
        )));
    }
    let prepared_key = cache_key(&json!([1, "torch", key, format.as_str()]));
    let output = cache.join(&name).join(prepared_key);
    let raw = raw()?;
    let Some(_lock) = lock_preparation(&output, options.offline)? else {
        return Ok(output);
    };
    publish_derived(output, |staging| {
        require_torch()?.convert_prepared(location, &raw, staging, format)?;
        write_raw_link(staging, cache, &raw)
    })
}

fn valid_key(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn raw_source_key(provider: &str, raw: &RawEntry) -> String {
    let key = raw
        .metadata
        .source_key
        .as_deref()
        .unwrap_or_else(|| raw.root.file_name().unwrap().to_str().unwrap());
    format!("{provider}/{key}/{}", raw.metadata.identity())
}

fn referenced_entry(parent: &Path, key: &str) -> DataResult<PathBuf> {
    let reference = parent.join(".refs").join(key);
    match fs::read_to_string(&reference) {
        Ok(target) if valid_key(&target) => Ok(parent.join(target)),
        Ok(_) => Err(cache::corrupt(&reference, "invalid version reference")),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(parent.join(key)),
        Err(err) => Err(err.into()),
    }
}

fn remote_key(
    location: &str,
    revision: Option<&str>,
    extract: bool,
    selection: Option<&DataFiles>,
) -> String {
    if let Some(selection) = selection {
        cache_key(&json!([
            location,
            revision,
            "selection",
            tabular::selection_key(Some(selection))
        ]))
    } else {
        cache_key(&json!([location, revision, extract]))
    }
}

fn update_reference(parent: &Path, key: &str, target: &Path) -> DataResult<()> {
    let refs = parent.join(".refs");
    fs::create_dir_all(&refs)?;
    let mut temp = tempfile::NamedTempFile::new_in(&refs)?;
    use io::Write;
    temp.write_all(target.file_name().unwrap().as_encoded_bytes())?;
    temp.persist(refs.join(key)).map_err(|err| err.error)?;
    Ok(())
}

fn missing_download() -> crate::errors::DataError {
    io::Error::new(
        io::ErrorKind::NotFound,
        "dataset source is absent from the Rivet cache",
    )
    .into()
}

fn cached_remote(
    parent: &Path,
    key: &str,
    source_key: &str,
    options: &DownloadOptions,
) -> DataResult<Option<RawEntry>> {
    let result = referenced_entry(parent, key)
        .and_then(|entry| RawEntry::read(&entry))
        .and_then(|raw| {
            if let Some(raw) = &raw {
                if raw
                    .metadata
                    .source_key
                    .as_deref()
                    .is_some_and(|key| key != source_key)
                {
                    return Err(cache::corrupt(
                        &raw.root,
                        "download version reference points at a different source",
                    ));
                }
                raw.verify_http(options.sha256.as_deref(), options.verify)?;
            }
            Ok(raw)
        });
    match result {
        Err(err) if !options.offline && is_corrupt(&err) => Ok(None),
        result => result,
    }
}

fn fetch_http(
    parent: &Path,
    location: &str,
    extract: bool,
    options: &DownloadOptions,
) -> DataResult<RawEntry> {
    let source = DownloadSource::Http(location);
    let active_key = cache_key(&json!(["http-active", location]));
    let requested = remote_key(location, None, extract, None);
    let extracted_source = cache_key(&json!([location, true]));
    let original_source = cache_key(&json!([location, false]));
    let active = || -> DataResult<Option<RawEntry>> {
        let raw = referenced_entry(parent, &active_key)
            .and_then(|entry| RawEntry::read(&entry))
            .and_then(|raw| {
                let Some(raw) = raw else { return Ok(None) };
                if raw.metadata.provider != "http"
                    || raw
                        .metadata
                        .source_key
                        .as_deref()
                        .is_some_and(|key| key != extracted_source && key != original_source)
                {
                    return Err(cache::corrupt(
                        &raw.root,
                        "HTTP view points at a different source",
                    ));
                }
                if !extract && raw.http_original().is_none() {
                    return Ok(None);
                }
                raw.verify_http(options.sha256.as_deref(), options.verify)?;
                Ok(Some(raw))
            });
        match raw {
            Err(err) if !options.offline && is_corrupt(&err) => Ok(None),
            raw => raw,
        }
    };
    let view = |mut raw: RawEntry| {
        if !extract {
            raw.path = raw.http_original().ok_or_else(missing_download)?;
        }
        Ok(raw)
    };
    let ready = |raw: &RawEntry| {
        !extract
            || raw.path.is_dir()
            || raw.metadata.source_key.as_deref() == Some(&extracted_source)
    };

    if !options.refresh
        && let Some(raw) = active()?
        && ready(&raw)
    {
        return view(raw);
    }

    // Serialize both views on miss so simultaneous archive and extraction
    // requests share one network fetch.
    let _lock = if options.offline {
        None
    } else {
        Some(lock_entry(&parent.join(&active_key))?)
    };
    let lookup = |extract| {
        cached_remote(
            parent,
            &remote_key(location, None, extract, None),
            &cache_key(&json!([location, extract])),
            options,
        )
    };
    let mut raw = if options.refresh {
        None
    } else {
        match active()? {
            Some(raw) => Some(raw),
            None => match lookup(extract)? {
                Some(raw) => Some(raw),
                None => lookup(!extract)?,
            },
        }
    };
    if raw.is_none() {
        raw = Some(fetch_remote(
            parent, &requested, &source, extract, options, None, None,
        )?);
    }
    let mut raw = raw.unwrap();
    if !extract && raw.http_original().is_none() {
        raw = match lookup(false)? {
            Some(original) => original,
            None => fetch_remote(parent, &requested, &source, false, options, None, None)?,
        };
    }
    if !ready(&raw) {
        if let Some(cached) =
            lookup(true)?.filter(|cached| cached.metadata.identity() == raw.metadata.identity())
        {
            raw = cached;
        } else {
            let materialize = DownloadOptions {
                offline: false,
                refresh: true,
                ..options.clone()
            };
            raw = fetch_remote(
                parent,
                &requested,
                &source,
                true,
                &materialize,
                Some(&raw),
                None,
            )?;
        }
    }
    if !options.offline
        && referenced_entry(parent, &active_key)
            .ok()
            .and_then(|path| path.file_name().map(|name| name.to_owned()))
            .as_deref()
            != raw.root.file_name()
    {
        update_reference(parent, &active_key, &raw.root)?;
    }
    view(raw)
}

fn fetch_remote(
    parent: &Path,
    key: &str,
    source: &DownloadSource<'_>,
    extract: bool,
    options: &DownloadOptions,
    http_original: Option<&RawEntry>,
    selection: Option<&DataFiles>,
) -> DataResult<RawEntry> {
    let source_key = source.source_key(extract);
    let location = source.location();
    if !options.refresh {
        if let Some(raw) = cached_remote(parent, key, &source_key, options)? {
            return Ok(raw);
        }
        if options.offline {
            return Err(missing_download());
        }
    }
    let request = parent.join(key);
    let _request_lock = lock_entry(&request)?;
    if !options.refresh
        && let Some(raw) = cached_remote(parent, key, &source_key, options)?
    {
        return Ok(raw);
    }
    let current = match referenced_entry(parent, key) {
        Err(err) if is_corrupt(&err) => request.clone(),
        result => result?,
    };
    let temp = tempfile::Builder::new()
        .prefix(".download-")
        .tempdir_in(parent)?;
    let staging = temp.path().join("entry");
    fs::create_dir(&staging)?;
    let payload = staging.join("data");
    let revision = options.revision.as_deref();
    let mut metadata = RawMetadata {
        version: 1,
        provider: source.provider().to_owned(),
        source: Some(if matches!(source, DownloadSource::HuggingFace(_)) {
            format!("hf:{location}")
        } else {
            let mut url = parse_url(location)?;
            let _ = url.set_username("");
            let _ = url.set_password(None);
            url.set_query(None);
            url.set_fragment(None);
            url.into()
        }),
        source_key: Some(source_key),
        requested_revision: options.revision.clone(),
        revision: None,
        etag: None,
        sha256: None,
        snapshot_sha256: None,
        files: Vec::new(),
        content_sha256: BTreeMap::new(),
    };
    let partials = parent.parent().unwrap().join(".partials");
    if matches!(
        source,
        DownloadSource::HuggingFace(_) | DownloadSource::Http(_)
    ) && http_original.is_none()
    {
        transfer::prune_partials(&partials)?;
    }
    let artifact = match source {
        DownloadSource::Directory { directory, .. } => {
            metadata.content_sha256 = directory.snapshot(&payload)?;
            metadata.snapshot_sha256 = Some(cache_key(&json!(metadata.content_sha256)));
            inventory(&staging, &payload, &mut metadata.files)?;
            payload
        }
        DownloadSource::HuggingFace(repo) => {
            let snapshot = remote::hugging_face(
                repo,
                revision,
                &payload,
                parent,
                metadata.source_key.as_deref().unwrap(),
                selection,
            )?;
            metadata.revision = Some(snapshot.commit);
            metadata.content_sha256 = snapshot.content_sha256;
            inventory(&staging, &payload, &mut metadata.files)?;
            payload
        }
        DownloadSource::Git(url) => {
            metadata.revision = Some(remote::git(url, &payload, revision)?);
            inventory(&staging, &payload, &mut metadata.files)?;
            payload
        }
        DownloadSource::Http(url) => {
            let response = remote::http(
                url,
                &payload,
                extract,
                options.sha256.as_deref(),
                http_original,
                &partials,
            )?;
            metadata
                .files
                .push((relative_file(&staging, &response.original)?, response.size));
            if response.artifact.is_dir() {
                inventory(&staging, &response.artifact, &mut metadata.files)?;
            }
            metadata.etag = response.etag;
            metadata.sha256 = Some(response.sha256);
            response.artifact
        }
        DownloadSource::Torch(_) => unreachable!("torchvision uses its own cache preparation"),
    };
    metadata.write(&staging)?;
    write_artifact(
        &staging,
        &artifact,
        match source {
            DownloadSource::HuggingFace(repo) => repo,
            _ => source.name(),
        },
    )?;
    RawEntry::read(&staging)?.expect("staged download exists");

    let current_metadata = RawMetadata::read(&current);
    let repair_or_reuse = match current_metadata {
        Ok(Some(old)) => {
            old.source_key == metadata.source_key && old.identity() == metadata.identity()
        }
        Ok(None) => match RawEntry::read(&current) {
            Err(err) if is_corrupt(&err) => true,
            result => result?.is_none(),
        },
        Err(err) if is_corrupt(&err) => true,
        Err(err) => return Err(err),
    };
    let target = if repair_or_reuse {
        current
    } else if current != request
        && RawMetadata::read(&request)
            .is_ok_and(|raw| raw.is_some_and(|old| old.identity() == metadata.identity()))
    {
        // A mutable ref can return to the version first published at its legacy key.
        request.clone()
    } else {
        parent.join(cache_key(&json!(["snapshot", key, metadata.identity()])))
    };
    let _target_lock = (target != request)
        .then(|| lock_entry(&target))
        .transpose()?;
    let reuse = RawEntry::read(&target).and_then(|raw| {
        let Some(raw) = raw else { return Ok(false) };
        if raw.metadata.identity() != metadata.identity()
            || raw.metadata.content_sha256 != metadata.content_sha256
        {
            return Ok(false);
        }
        raw.verify_http(options.sha256.as_deref(), options.verify)?;
        Ok(true)
    });
    match reuse {
        Ok(true) => {}
        result => {
            if let Err(err) = result
                && !is_corrupt(&err)
            {
                return Err(err);
            }
            if cache::entry_exists(&target)? {
                detach_entry(&target)?;
            }
            fs::rename(&staging, &target)?;
        }
    }
    // Keep exact commits addressable after the branch or tag moves.
    if let Some(commit) = &metadata.revision {
        let pinned = remote_key(location, Some(commit), extract, selection);
        if pinned != key
            && cached_remote(
                parent,
                &pinned,
                metadata.source_key.as_deref().unwrap(),
                options,
            )?
            .is_none()
        {
            update_reference(parent, &pinned, &target)?;
        }
    }
    if target != request || cache::entry_exists(&parent.join(".refs").join(key))? {
        update_reference(parent, key, &target)?;
    }
    RawEntry::read(&target)?.ok_or_else(missing_download)
}

fn write_artifact(staging: &Path, path: &Path, name: &str) -> DataResult<()> {
    if !name.is_empty() {
        fs::write(staging.join("dataset-name"), name)?;
    }
    let relative = path.strip_prefix(staging).map_err(invalid_argument)?;
    fs::write(
        staging.join("artifact"),
        relative.to_string_lossy().as_bytes(),
    )?;
    Ok(())
}

fn download_raw(
    entry: &Path,
    offline: bool,
    name: &str,
    fetch: impl FnOnce(&Path) -> DataResult<PathBuf>,
) -> DataResult<PathBuf> {
    match RawEntry::read(entry) {
        Ok(Some(raw)) => return Ok(raw.path),
        Ok(None) if offline => return Err(missing_download()),
        Ok(None) => {}
        Err(err) if !offline && is_corrupt(&err) => {}
        Err(err) => return Err(err),
    }
    let _lock = lock_entry(entry)?;
    match RawEntry::read(entry) {
        Ok(Some(raw)) => return Ok(raw.path),
        Ok(None) => {}
        Err(err) if is_corrupt(&err) => {
            detach_entry(entry)?;
        }
        Err(err) => return Err(err),
    }
    let temp = tempfile::Builder::new()
        .prefix(".download-")
        .tempdir_in(entry.parent().unwrap())?;
    let staging = temp.path().join("entry");
    fs::create_dir(&staging)?;
    let path = fetch(&staging.join("data"))?;
    write_artifact(&staging, &path, name)?;
    RawEntry::read(&staging)?.expect("staged download exists");
    fs::rename(&staging, entry)?;
    RawEntry::read(entry)?
        .map(|raw| raw.path)
        .ok_or_else(missing_download)
}

fn write_raw_link(staging: &Path, cache: &Path, raw: &Path) -> DataResult<()> {
    let relative_to = |base: &Path| {
        raw.strip_prefix(base).map(Path::to_owned).ok().or_else(|| {
            raw.strip_prefix(base.canonicalize().ok()?)
                .map(Path::to_owned)
                .ok()
        })
    };
    let relative = relative_to(&download_cache_for(cache))
        .ok_or_else(|| invalid_argument("original artifact is outside the Rivet download cache"))?;
    fs::write(
        staging.join("download-artifact"),
        relative.to_string_lossy().as_bytes(),
    )?;
    Ok(())
}

// The caller keeps the lock through publication, including archive extraction.
fn lock_preparation(output: &Path, offline: bool) -> DataResult<Option<fs::File>> {
    let complete = || match prepared_manifest(output) {
        Ok(Some(_)) if !output.join(cache::PREPARED_FILES).is_file() => {
            if offline {
                Err(cache::corrupt(output, "missing prepared inventory"))
            } else {
                Ok(false)
            }
        }
        Ok(manifest) => Ok(manifest.is_some()),
        Err(err) if !offline && is_corrupt(&err) => Ok(false),
        Err(err) => Err(err),
    };
    if complete()? {
        return Ok(None);
    }
    let lock = lock_entry(output)?;
    if complete()? {
        return Ok(None);
    }
    Ok(Some(lock))
}

fn publish_derived(
    output: PathBuf,
    convert: impl FnOnce(&Path) -> DataResult<()>,
) -> DataResult<PathBuf> {
    let parent = output.parent().unwrap();
    let temp = tempfile::Builder::new()
        .prefix(".convert-")
        .tempdir_in(parent)?;
    let staging = temp.path().join("dataset");
    convert(&staging)?;
    write_prepared_inventory(&staging)?;
    if prepared_manifest(&staging)?.is_none() {
        return Err(io::Error::other("conversion did not produce a dataset manifest").into());
    }
    if cache::entry_exists(&output)? {
        detach_entry(&output)?;
    }
    fs::rename(staging, &output)?;
    Ok(output)
}

fn relative_path(value: &str) -> DataResult<&Path> {
    let path = Path::new(value);
    if path.components().next().is_none()
        || !path
            .components()
            .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
        || !path
            .components()
            .any(|part| matches!(part, Component::Normal(_)))
    {
        return Err(invalid_argument(format!(
            "expected a relative dataset path: {value:?}"
        )));
    }
    Ok(path)
}

// Match Python's json.dumps representation so existing raw and derived entries stay reusable.
fn cache_key(value: &Value) -> String {
    fn encode(value: &Value, out: &mut String) {
        use std::fmt::Write;
        match value {
            Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    encode(item, out);
                }
                out.push(']');
            }
            Value::Object(items) => {
                out.push('{');
                for (index, (key, item)) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    encode(&json!(key), out);
                    out.push_str(": ");
                    encode(item, out);
                }
                out.push('}');
            }
            Value::String(value) => {
                for ch in serde_json::to_string(value).unwrap().chars() {
                    match ch {
                        '\u{7f}'..=char::MAX => {
                            for unit in ch.encode_utf16(&mut [0; 2]) {
                                write!(out, "\\u{unit:04x}").unwrap();
                            }
                        }
                        _ => out.push(ch),
                    }
                }
            }
            _ => out.push_str(&value.to_string()),
        }
    }
    let mut encoded = String::new();
    encode(value, &mut encoded);
    hex::encode(Sha256::digest(encoded.as_bytes()))
}

fn parse_url(value: &str) -> DataResult<Url> {
    Url::parse(value).map_err(invalid_argument)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn memory_dataset_uses_the_directory_snapshot_cache() {
        let temp = tempfile::tempdir().unwrap();
        let operator = opendal::Operator::new(opendal::services::Memory::default()).unwrap();
        let runtime = storage::runtime().unwrap();
        runtime
            .block_on(operator.write("nested/train.jsonl", "{\"id\":1}\n"))
            .unwrap();
        let options = DownloadOptions {
            cache_dir: Some(temp.path().to_owned()),
            ..Default::default()
        };
        let first = download_memory_dataset("test", &operator, &options).unwrap();
        assert_eq!(
            fs::read_to_string(first.join("nested/train.jsonl")).unwrap(),
            "{\"id\":1}\n"
        );

        runtime
            .block_on(operator.write("nested/train.jsonl", "{\"id\":2}\n"))
            .unwrap();
        let refreshed = DownloadOptions {
            refresh: true,
            ..options.clone()
        };
        let second = download_memory_dataset("test", &operator, &refreshed).unwrap();
        assert_ne!(first, second);
        assert_eq!(
            fs::read_to_string(second.join("nested/train.jsonl")).unwrap(),
            "{\"id\":2}\n"
        );
        assert_eq!(
            fs::read_to_string(first.join("nested/train.jsonl")).unwrap(),
            "{\"id\":1}\n"
        );

        let empty = opendal::Operator::new(opendal::services::Memory::default()).unwrap();
        let offline = DownloadOptions {
            offline: true,
            ..options
        };
        assert_eq!(
            download_memory_dataset("test", &empty, &offline).unwrap(),
            second
        );
        let prepared = prepare_downloaded_path(&second, &offline, None)
            .unwrap()
            .unwrap();
        assert!(prepared.join("train.arrow").is_file());
        assert!(
            super::super::list_datasets(temp.path())
                .unwrap()
                .iter()
                .any(|entry| { entry.provider == Some("memory") && entry.path == second })
        );
    }

    #[test]
    fn prepares_once_when_two_writers_miss_the_cache() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("dataset").join("key");
        let ready = Barrier::new(2);
        let conversions = AtomicUsize::new(0);

        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    ready.wait();
                    if let Some(_lock) = lock_preparation(&output, false).unwrap() {
                        publish_derived(output.clone(), |staging| {
                            conversions.fetch_add(1, Ordering::Relaxed);
                            fs::create_dir(staging)?;
                            fs::write(staging.join("train.arrow"), b"split")?;
                            fs::write(
                                staging.join("dataset.json"),
                                br#"{"format_version":2,"dataset":{"name":"test"},"splits":{"train":{"uri":"train.arrow"}}}"#,
                            )?;
                            Ok(())
                        })
                        .unwrap();
                    }
                });
            }
        });

        assert_eq!(conversions.load(Ordering::Relaxed), 1);
        assert!(prepared_manifest(&output).unwrap().is_some());
    }
}
