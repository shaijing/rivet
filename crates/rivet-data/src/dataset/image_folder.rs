use std::path::{Path, PathBuf};

use walkdir::WalkDir;

use crate::errors::{DataResult, invalid_argument};

const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "bmp", "webp"];

/// Return the names of immediate class directories in lexicographic order.
pub fn class_directories(root: &Path) -> DataResult<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            let name = entry.file_name().into_string().map_err(|name| {
                invalid_argument(format!("class directory name is not valid UTF-8: {name:?}"))
            })?;
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

/// Return regular image files recursively, without following symbolic links.
pub fn image_paths_under(root: &Path) -> DataResult<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in WalkDir::new(root) {
        let entry = entry.map_err(invalid_argument)?;
        if entry.file_type().is_file() && is_image_path(entry.path()) {
            paths.push(entry.into_path());
        }
    }
    paths.sort();
    Ok(paths)
}

pub(crate) fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            IMAGE_EXTENSIONS
                .iter()
                .any(|known| extension.eq_ignore_ascii_case(known))
        })
}
