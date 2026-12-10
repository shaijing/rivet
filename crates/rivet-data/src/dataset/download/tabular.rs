use std::collections::{BTreeMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::{fs, io};

use glob::{MatchOptions, Pattern};
use serde_json::json;
use walkdir::WalkDir;

use super::{
    DataFiles, DownloadOptions, cache_key, lock_preparation, publish_derived, relative_path,
    write_raw_link,
};
#[cfg(feature = "lance")]
use crate::dataset::prepare::convert_lance_split;
use crate::dataset::{DatasetManifest, PreparedFormat, convert_files, manifest_path};
use crate::errors::{DataResult, invalid_argument};

const SPLITS: [&str; 5] = ["train", "test", "dev", "val", "validation"];

pub(super) enum PreparationSource {
    Local(Option<BTreeMap<String, Vec<PathBuf>>>),
    Download,
    RemoteLoad,
}

pub(super) fn validate_options(options: &DownloadOptions) -> DataResult<()> {
    if let Some(DataFiles::Splits(splits)) = &options.data_files {
        if splits.is_empty() {
            return Err(invalid_argument(
                "data_files must declare at least one split",
            ));
        }
        for split in splits.keys() {
            if split.is_empty()
                || !split
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
            {
                return Err(invalid_argument(format!("invalid split name: {split:?}")));
            }
        }
    }
    if let Some(columns) = &options.json_columns {
        let names: HashSet<_> = columns.iter().collect();
        if columns.is_empty()
            || columns.iter().any(String::is_empty)
            || names.len() != columns.len()
        {
            return Err(invalid_argument(
                "json_columns must contain unique, nonempty column names",
            ));
        }
    }
    Ok(())
}

pub(super) fn selection_key(selection: Option<&DataFiles>) -> serde_json::Value {
    match selection {
        Some(DataFiles::File(path)) => json!(path),
        Some(DataFiles::Splits(splits)) => json!(splits),
        None => json!(null),
    }
}

pub(super) fn derive(
    cache: &Path,
    name: &str,
    source_key: &str,
    options: &DownloadOptions,
    format: PreparedFormat,
    source: PreparationSource,
    raw: &Path,
) -> DataResult<PathBuf> {
    validate_options(options)?;
    let files = selection_key(options.data_files.as_ref());
    let name: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let name: String = name.trim_matches('-').chars().take(80).collect();
    let name = if name.is_empty() { "dataset" } else { &name };
    let key = cache_key(&json!([
        2,
        source_key,
        files,
        options.json_columns,
        format.as_str()
    ]));
    let output = cache.join(name).join(key);
    let Some(_lock) = lock_preparation(&output, options.offline)? else {
        return Ok(output);
    };

    let local = matches!(source, PreparationSource::Local(_));
    let compressed = raw.is_file() && !is_tabular_file(raw);
    let extraction = (compressed && local).then(tempfile::tempdir).transpose()?;
    let payload = if let Some(temp) = &extraction {
        extract(raw, &temp.path().join("data"))?.unwrap_or_else(|| raw.to_owned())
    } else if compressed {
        cached_extraction(source_key, raw)?.unwrap_or_else(|| raw.to_owned())
    } else {
        raw.to_owned()
    };
    let finish = |staging: &Path| {
        if !matches!(source, PreparationSource::Local(_)) {
            write_raw_link(staging, cache, raw)?;
        }
        Ok(())
    };
    if options.data_files.is_none()
        && let Some(root) = find_bundle_root(&payload)?
    {
        if matches!(source, PreparationSource::RemoteLoad)
            && payload == raw
            && bundle_matches_format(&root, format)?
        {
            return Ok(root);
        }
        return publish_derived(output, |staging| {
            convert_bundle(
                &root,
                staging,
                name,
                format,
                !matches!(source, PreparationSource::Local(_)),
            )?;
            finish(staging)
        });
    }
    let base = if payload.is_dir() {
        &payload
    } else {
        payload.parent().unwrap()
    };
    let groups = match source {
        PreparationSource::Local(Some(ref groups)) => groups.clone(),
        _ => select_files(&payload, base, options.data_files.as_ref(), None)?,
    };
    let root = base.canonicalize()?;
    for path in groups.values().flatten() {
        if !path.canonicalize()?.starts_with(&root) {
            return Err(invalid_argument(format!(
                "data file leaves the download directory: {}",
                path.display()
            )));
        }
    }
    if !local
        && groups.len() == 1
        && let Some((split, paths)) = groups.first_key_value()
        && let [path] = paths.as_slice()
        && path.is_file()
        && options.json_columns.is_none()
        && matches_format(path, format)?
    {
        return publish_derived(output, |staging| {
            fs::create_dir_all(staging)?;
            let file = format!("{split}.arrow");
            let rows = arrow_rows(path, format)?;
            super::cache::clone_or_copy(path, &staging.join(&file))?;
            let manifest = json!({
                "format_version": 2,
                "dataset": {"name": name},
                "splits": {split: {"uri": file, "num_rows": rows}},
            });
            serde_json::to_writer_pretty(
                fs::File::create(staging.join("dataset.json"))?,
                &manifest,
            )
            .map_err(io::Error::other)?;
            finish(staging)
        });
    }
    publish_derived(output, |staging| {
        convert_files(
            staging,
            name,
            groups,
            options.json_columns.as_deref(),
            !matches!(&options.data_files, Some(DataFiles::Splits(_))),
            format,
        )?;
        finish(staging)
    })
}

fn extract(raw: &Path, target: &Path) -> DataResult<Option<PathBuf>> {
    if super::archive::unpack(raw, target)? {
        Ok(Some(target.to_owned()))
    } else {
        super::archive::decompress_file(raw, target)
    }
}

fn cached_extraction(source_key: &str, raw: &Path) -> DataResult<Option<PathBuf>> {
    let entry = raw
        .ancestors()
        .find(|path| path.join("download.json").is_file())
        .ok_or_else(|| invalid_argument("remote raw file has no cache entry"))?;
    let output = entry
        .join(".expanded")
        .join(cache_key(&json!([1, source_key])));
    let check = || -> DataResult<Option<Option<PathBuf>>> {
        let marker = match fs::read_to_string(output.join("artifact")) {
            Ok(marker) => marker,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err.into()),
        };
        match super::cache::validate_prepared_inventory(&output) {
            Ok(true) => {}
            Ok(false) => return Ok(None),
            Err(err) if super::is_corrupt(&err) => return Ok(None),
            Err(err) => return Err(err),
        }
        if marker.is_empty() {
            return Ok(Some(None));
        }
        let Ok(relative) = relative_path(&marker) else {
            return Ok(None);
        };
        let path = output.join(relative);
        if !path.exists() || !path.canonicalize()?.starts_with(output.canonicalize()?) {
            return Ok(None);
        }
        Ok(Some(Some(path)))
    };
    if let Some(payload) = check()? {
        return Ok(payload);
    }
    let _lock = super::lock_entry(entry)?;
    if let Some(payload) = check()? {
        return Ok(payload);
    }
    if !entry.join("download.json").is_file() {
        return Err(super::missing_download());
    }
    fs::create_dir_all(output.parent().unwrap())?;
    let staging = tempfile::tempdir_in(output.parent().unwrap())?;
    let entry = staging.path().join("entry");
    fs::create_dir(&entry)?;
    let path = extract(raw, &entry.join("data"))?;
    let relative = path
        .as_ref()
        .map(|path| super::cache::relative_file(&entry, path))
        .transpose()?;
    fs::write(
        entry.join("artifact"),
        relative.as_deref().unwrap_or_default(),
    )?;
    super::cache::write_prepared_inventory(&entry)?;
    if super::cache::entry_exists(&output)? {
        super::detach_entry(&output)?;
    }
    fs::rename(entry, &output)?;
    Ok(relative.map(|path| output.join(path)))
}

fn arrow_rows(path: &Path, format: PreparedFormat) -> DataResult<usize> {
    if format != PreparedFormat::ArrowIpcFile {
        return crate::dataset::prepare::open_file(path, None)?
            .try_fold(0, |rows, batch| batch.map(|batch| rows + batch.num_rows()))
            .map_err(Into::into);
    }
    // IPC file footers index record batch messages. Only their metadata is
    // needed for row counts, regardless of compression or dictionary encoding.
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Arrow IPC file metadata",
        )
    };
    let mut input = fs::File::open(path)?;
    let tail_offset = input.seek(SeekFrom::End(-10))?;
    let mut tail = [0; 10];
    input.read_exact(&mut tail)?;
    let footer_size = arrow::ipc::reader::read_footer_length(tail)?;
    let footer_offset = tail_offset
        .checked_sub(footer_size as u64)
        .ok_or_else(invalid)?;
    input.seek(SeekFrom::Start(footer_offset))?;
    let mut footer = vec![0; footer_size];
    input.read_exact(&mut footer)?;
    let footer = arrow::ipc::root_as_footer(&footer).map_err(|_| invalid())?;
    let blocks = footer.recordBatches().ok_or_else(invalid)?;
    let mut message = Vec::new();
    let mut rows = 0usize;
    for block in blocks {
        let offset = u64::try_from(block.offset()).map_err(|_| invalid())?;
        let size = usize::try_from(block.metaDataLength()).map_err(|_| invalid())?;
        let body = u64::try_from(block.bodyLength()).map_err(|_| invalid())?;
        if offset
            .checked_add(size as u64)
            .and_then(|end| end.checked_add(body))
            .is_none_or(|end| end > footer_offset)
        {
            return Err(invalid().into());
        }
        input.seek(SeekFrom::Start(offset))?;
        message.resize(size, 0);
        input.read_exact(&mut message)?;
        let prefix = if message.starts_with(&[0xff; 4]) {
            8
        } else {
            4
        };
        let header = message.get(prefix..).ok_or_else(invalid)?;
        let batch = arrow::ipc::root_as_message(header)
            .map_err(|_| invalid())?
            .header_as_record_batch()
            .ok_or_else(invalid)?;
        let batch_rows = usize::try_from(batch.length()).map_err(|_| invalid())?;
        rows = rows.checked_add(batch_rows).ok_or_else(invalid)?;
    }
    Ok(rows)
}

pub(in crate::dataset) fn is_tabular_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "parquet"
                    | "arrow"
                    | "ipc"
                    | "feather"
                    | "csv"
                    | "tsv"
                    | "jsonl"
                    | "ndjson"
                    | "json"
            )
        })
}

pub(super) fn match_selection(
    candidates: &[PathBuf],
    base: &Path,
    selection: &DataFiles,
) -> DataResult<BTreeMap<String, Vec<PathBuf>>> {
    if let DataFiles::File(file) = selection {
        let path = base.join(relative_path(file)?);
        if !candidates.contains(&path) {
            return Err(invalid_argument(format!(
                "downloaded file not found: {file:?}"
            )));
        }
        return Ok(BTreeMap::from([("train".into(), vec![path])]));
    }
    let mut groups = BTreeMap::new();
    let DataFiles::Splits(splits) = selection else {
        unreachable!()
    };
    let flags = MatchOptions {
        case_sensitive: true,
        require_literal_separator: true,
        require_literal_leading_dot: false,
    };
    for (split, patterns) in splits {
        let mut selected = Vec::new();
        let mut seen = HashSet::new();
        for pattern in patterns {
            let normalized = relative_path(pattern)?
                .components()
                .filter_map(|part| match part {
                    std::path::Component::Normal(value) => value.to_str(),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("/");
            let pattern = Pattern::new(&normalized).map_err(invalid_argument)?;
            for path in candidates {
                let relative = path.strip_prefix(base).map_err(invalid_argument)?;
                if pattern.matches_path_with(relative, flags) && seen.insert(path) {
                    selected.push(path.clone());
                }
            }
        }
        if selected.is_empty() {
            return Err(invalid_argument(format!(
                "no downloaded files matched split {split:?}"
            )));
        }
        groups.insert(split.clone(), selected);
    }
    Ok(groups)
}

pub(super) fn select_files(
    payload: &Path,
    base: &Path,
    selection: Option<&DataFiles>,
    excluded: Option<&Path>,
) -> DataResult<BTreeMap<String, Vec<PathBuf>>> {
    select_files_if_present(payload, base, selection, excluded)?.ok_or_else(no_tabular_files)
}

pub(super) fn select_files_if_present(
    payload: &Path,
    base: &Path,
    selection: Option<&DataFiles>,
    excluded: Option<&Path>,
) -> DataResult<Option<BTreeMap<String, Vec<PathBuf>>>> {
    if let Some(selection @ DataFiles::File(file)) = selection {
        let path = base.join(relative_path(file)?);
        let candidates = if path.is_file()
            && (!payload.is_file() || path == payload)
            && match excluded {
                Some(excluded) => !path.canonicalize()?.starts_with(excluded),
                None => true,
            } {
            vec![path]
        } else {
            Vec::new()
        };
        return match_selection(&candidates, base, selection).map(Some);
    }
    let candidates = if payload.is_file() {
        vec![payload.to_owned()]
    } else {
        let mut paths = Vec::new();
        for entry in WalkDir::new(payload)
            .into_iter()
            .filter_entry(|entry| excluded.is_none_or(|excluded| entry.path() != excluded))
        {
            let entry = entry.map_err(io::Error::from)?;
            let kind = entry.file_type();
            if (selection.is_some() || is_tabular_file(entry.path()))
                && (kind.is_file() || (kind.is_symlink() && entry.path().is_file()))
            {
                paths.push(entry.into_path());
            }
        }
        paths.sort();
        paths
    };
    if let Some(selection) = selection {
        return match_selection(&candidates, base, selection).map(Some);
    }
    infer_splits_if_present(candidates, base, payload.is_dir())
}

pub(super) fn infer_splits(
    candidates: Vec<PathBuf>,
    base: &Path,
    directory: bool,
) -> DataResult<BTreeMap<String, Vec<PathBuf>>> {
    infer_splits_if_present(candidates, base, directory)?.ok_or_else(no_tabular_files)
}

fn no_tabular_files() -> crate::errors::DataError {
    invalid_argument("no supported data files found in the download")
}

fn infer_splits_if_present(
    candidates: Vec<PathBuf>,
    base: &Path,
    directory: bool,
) -> DataResult<Option<BTreeMap<String, Vec<PathBuf>>>> {
    let mut groups = BTreeMap::<String, Vec<PathBuf>>::new();
    let mut extensions = HashSet::new();
    for path in candidates {
        let relative = path.strip_prefix(base).unwrap();
        let name = path.file_name().unwrap().to_string_lossy();
        let extension = path
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        if !is_tabular_file(&path)
            || relative
                .iter()
                .any(|part| part.to_string_lossy().starts_with('.') || part == "__MACOSX")
            || (directory
                && matches!(
                    &*name,
                    "dataset.json" | "dataset_infos.json" | "dataset_info.json"
                ))
            || name.ends_with(".metadata.json")
        {
            continue;
        }
        extensions.insert(extension);
        let stem = path
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .to_ascii_lowercase();
        let split = stem
            .split(['-', '_', '.'])
            .find(|part| SPLITS.contains(part))
            .or_else(|| {
                relative
                    .parent()
                    .unwrap()
                    .iter()
                    .rev()
                    .filter_map(|part| part.to_str())
                    .find(|part| SPLITS.contains(part))
            })
            .unwrap_or("train");
        groups.entry(split.into()).or_default().push(path);
    }
    if extensions.len() > 1 {
        return Err(invalid_argument(
            "multiple input formats found; select splits with data_files",
        ));
    }
    Ok((!groups.is_empty()).then_some(groups))
}

pub(super) fn is_lance_split_root(path: &Path) -> DataResult<bool> {
    if !path.is_dir() {
        return Ok(false);
    }
    for child in fs::read_dir(path)? {
        let child = child?.path();
        if child.extension().is_some_and(|ext| ext == "lance") && child.join("_versions").is_dir() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn find_bundle_root(payload: &Path) -> DataResult<Option<PathBuf>> {
    if !payload.is_dir() {
        return Ok(None);
    }
    let mut found = None;
    let mut dirs = WalkDir::new(payload).into_iter();
    while let Some(entry) = dirs.next() {
        let entry = entry.map_err(io::Error::from)?;
        if !entry.file_type().is_dir() {
            continue;
        }
        let path = entry.path();
        if path != payload && entry.file_name().to_string_lossy().starts_with('.') {
            dirs.skip_current_dir();
            continue;
        }
        let has_manifest =
            manifest_path(path).is_some_and(|manifest| DatasetManifest::load(manifest).is_ok());
        if path.extension().is_some_and(|ext| ext == "lance")
            || is_lance_split_root(path)?
            || has_manifest
        {
            if found.replace(path.to_owned()).is_some() {
                return Err(invalid_argument("download contains multiple dataset roots"));
            }
            dirs.skip_current_dir();
        }
    }
    Ok(found)
}

pub(super) fn convert_bundle(
    root: &Path,
    output: &Path,
    name: &str,
    format: PreparedFormat,
    confined: bool,
) -> DataResult<()> {
    let manifest = manifest_path(root)
        .map(|manifest| {
            if confined && !manifest.canonicalize()?.starts_with(root.canonicalize()?) {
                return Err(invalid_argument("dataset manifest leaves the cache"));
            }
            DatasetManifest::load(manifest)
        })
        .transpose()?;
    let paths = if let Some(manifest) = &manifest {
        manifest
            .splits
            .iter()
            .map(|(name, split)| {
                Ok((
                    name.clone(),
                    manifest.split_path(root, name, split)?,
                    split.num_rows,
                ))
            })
            .collect::<DataResult<Vec<_>>>()?
    } else if root.extension().is_some_and(|ext| ext == "lance") {
        vec![("train".to_owned(), root.to_owned(), None)]
    } else {
        let mut paths = Vec::new();
        for entry in fs::read_dir(root)? {
            let path = entry?.path();
            if path.is_dir() && path.extension().is_some_and(|ext| ext == "lance") {
                paths.push((
                    path.file_stem().unwrap().to_string_lossy().into_owned(),
                    path,
                    None,
                ));
            }
        }
        paths
    };

    fs::create_dir_all(output)?;
    let root = root.canonicalize()?;
    let mut splits = BTreeMap::new();
    let writer = crate::dataset::PreparedWriter::new(format)?;
    for (split, path, expected) in paths {
        if confined && !path.canonicalize()?.starts_with(&root) {
            return Err(invalid_argument(format!(
                "downloaded dataset path leaves the cache: {}",
                path.display()
            )));
        }
        if !super::archive::safe_component(&split) {
            return Err(invalid_argument(format!("invalid split name: {split:?}")));
        }
        let file = format!("{split}.{}", format.extension());
        let target = output.join(&file);
        let rows = if path.extension().is_some_and(|ext| ext == "lance") {
            PreparedFormat::Lance.ensure_available()?;
            #[cfg(feature = "lance")]
            {
                convert_lance_split(&path, &target, &writer)?
            }
            #[cfg(not(feature = "lance"))]
            unreachable!("validated Lance support")
        } else {
            let reader = crate::dataset::prepare::open_file(&path, None)?;
            writer.write_split(&target, reader.schema(), reader)?
        };
        if expected.is_some_and(|expected| rows != expected) {
            return Err(invalid_argument(format!(
                "manifest row count for split {split:?} does not match the source"
            )));
        }
        splits.insert(split, json!({"uri": file, "num_rows": rows}));
    }
    let value = if let Some(manifest) = manifest {
        let mut value = serde_json::to_value(manifest).map_err(io::Error::other)?;
        value["splits"] = json!(splits);
        value
    } else {
        json!({"format_version": 2, "dataset": {"name": name}, "splits": splits})
    };
    serde_json::to_writer_pretty(fs::File::create(output.join("dataset.json"))?, &value)
        .map_err(io::Error::other)?;
    Ok(())
}

pub(super) fn matches_format(path: &Path, format: PreparedFormat) -> DataResult<bool> {
    if path.is_dir() {
        return Ok(
            format == PreparedFormat::Lance && path.extension().is_some_and(|ext| ext == "lance")
        );
    }
    if format == PreparedFormat::Lance
        || !path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| {
                matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "arrow" | "ipc" | "feather"
                )
            })
    {
        return Ok(false);
    }
    let mut magic = [0; 6];
    fs::File::open(path)?.read_exact(&mut magic)?;
    Ok((magic == *b"ARROW1") == (format == PreparedFormat::ArrowIpcFile))
}

pub(super) fn bundle_matches_format(root: &Path, format: PreparedFormat) -> DataResult<bool> {
    let Some(manifest) = manifest_path(root) else {
        return Ok(false);
    };
    let canonical_root = root.canonicalize()?;
    if !manifest.canonicalize()?.starts_with(&canonical_root) {
        return Err(invalid_argument("dataset manifest leaves the cache"));
    }
    let manifest = DatasetManifest::load(manifest)?;
    for (name, split) in &manifest.splits {
        let path = manifest.split_path(root, name, split)?;
        if !path.canonicalize()?.starts_with(&canonical_root) {
            return Err(invalid_argument(format!(
                "downloaded dataset path leaves the cache: {}",
                path.display()
            )));
        }
        if !matches_format(&path, format)? {
            return Ok(false);
        }
    }
    Ok(true)
}
