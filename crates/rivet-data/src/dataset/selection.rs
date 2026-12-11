use std::collections::{BTreeMap, HashSet};
use std::io;
use std::path::{Component, Path, PathBuf};

use glob::{MatchOptions, Pattern};
use walkdir::WalkDir;

use crate::errors::{DataResult, invalid_argument};

const SPLITS: [&str; 5] = ["train", "test", "dev", "val", "validation"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataFiles {
    File(String),
    Splits(BTreeMap<String, Vec<String>>),
}

pub(super) fn relative_path(value: &str) -> DataResult<&Path> {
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

pub(super) fn is_tabular_file(path: &Path) -> bool {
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
        let relative = path.strip_prefix(base).map_err(|error| {
            invalid_argument(format!(
                "cannot resolve {} relative to {}: {error}",
                path.display(),
                base.display()
            ))
        })?;
        let name = match path.file_name() {
            Some(name) => name.to_string_lossy(),
            None => continue,
        };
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
        let Some(stem) = path.file_stem() else {
            continue;
        };
        let stem = stem.to_string_lossy().to_ascii_lowercase();
        let split = stem
            .split(['-', '_', '.'])
            .find(|part| SPLITS.contains(part))
            .or_else(|| {
                relative.parent().and_then(|parent| {
                    parent
                        .iter()
                        .rev()
                        .filter_map(|part| part.to_str())
                        .find(|part| SPLITS.contains(part))
                })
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
