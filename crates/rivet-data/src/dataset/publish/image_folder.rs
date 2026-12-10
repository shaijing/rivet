use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{BinaryBuilder, Int64Builder, StringArray, StructArray};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;
use serde_json::json;

use crate::dataset::image_folder::{class_directories, image_paths_under, is_image_path};
use crate::errors::{DataResult, invalid_argument};

const IMAGE_BATCH_ROWS: usize = 128;

pub(super) struct ImageFolder {
    pub(super) schema: SchemaRef,
    pub(super) splits: BTreeMap<String, ImageSplit>,
}

pub(super) struct ImageSplit {
    samples: Vec<(PathBuf, Option<i64>)>,
}

impl ImageFolder {
    pub(super) fn discover(root: &Path) -> DataResult<Self> {
        if !root.is_dir() {
            return Err(invalid_argument(
                "expected tabular files or an image directory",
            ));
        }
        let directories = visible_directories(root)?;
        let roots = if !directories.is_empty()
            && directories.iter().all(|name| split_name(name).is_some())
            && direct_images(root)?.is_empty()
        {
            let mut roots = BTreeMap::new();
            for name in directories {
                let split = split_name(&name).expect("recognized split directory");
                if roots.insert(split.to_owned(), root.join(name)).is_some() {
                    return Err(invalid_argument(format!(
                        "multiple image directories for split {split:?}"
                    )));
                }
            }
            roots
        } else {
            BTreeMap::from([("train".into(), root.to_owned())])
        };

        let mut splits = BTreeMap::new();
        let mut classes = BTreeSet::new();
        let mut unlabeled = false;
        for (split, root) in roots {
            let mut samples = Vec::new();
            for class in visible_directories(&root)? {
                let class_root = root.join(&class);
                for path in image_paths_under(&class_root)? {
                    if path
                        .strip_prefix(&class_root)
                        .expect("image below class directory")
                        .iter()
                        .any(|part| part.to_string_lossy().starts_with('.'))
                    {
                        continue;
                    }
                    classes.insert(class.clone());
                    samples.push((path, Some(class.clone())));
                }
            }
            let flat = direct_images(&root)?;
            unlabeled |= !flat.is_empty();
            samples.extend(flat.into_iter().map(|path| (path, None)));
            if !samples.is_empty() {
                splits.insert(split, samples);
            }
        }
        if splits.is_empty() {
            return Err(invalid_argument(
                "no supported tabular or image files found",
            ));
        }
        if unlabeled && !classes.is_empty() {
            return Err(invalid_argument(
                "image dataset mixes labeled and unlabeled files",
            ));
        }
        let classes: Vec<_> = classes.into_iter().collect();
        let labels: HashMap<_, _> = classes
            .iter()
            .enumerate()
            .map(|(index, class)| (class.as_str(), index as i64))
            .collect();
        let schema = image_schema(&classes);
        let splits = splits
            .into_iter()
            .map(|(split, samples)| {
                let samples = samples
                    .into_iter()
                    .map(|(path, class)| (path, class.map(|name| labels[name.as_str()])))
                    .collect();
                (split, ImageSplit { samples })
            })
            .collect();
        Ok(Self { schema, splits })
    }
}

impl ImageSplit {
    pub(super) fn len(&self) -> usize {
        self.samples.len()
    }

    // Image bytes are embedded unchanged. Include the Arrow binary/string
    // offsets, null path bitmap and optional Int64 labels in the estimate.
    pub(super) fn estimated_bytes(&self) -> DataResult<usize> {
        let row_overhead = 8 + 1 + if self.samples[0].1.is_some() { 8 } else { 0 };
        self.samples.iter().try_fold(0usize, |total, (path, _)| {
            let bytes = usize::try_from(fs::metadata(path)?.len()).unwrap_or(usize::MAX);
            Ok(total.saturating_add(bytes).saturating_add(row_overhead))
        })
    }

    pub(super) fn batches(
        &self,
        schema: SchemaRef,
    ) -> impl Iterator<Item = Result<RecordBatch, ArrowError>> + '_ {
        self.samples.chunks(IMAGE_BATCH_ROWS).map(move |samples| {
            let mut bytes = BinaryBuilder::new();
            let mut labels = Int64Builder::with_capacity(samples.len());
            for (path, label) in samples {
                let contents = fs::read(path).map_err(|error| {
                    ArrowError::IoError(format!("read image {}", path.display()), error)
                })?;
                bytes.append_value(contents);
                if let Some(label) = label {
                    labels.append_value(*label);
                }
            }
            let images = StructArray::new(
                image_fields(),
                vec![
                    Arc::new(bytes.finish()),
                    Arc::new(StringArray::new_null(samples.len())),
                ],
                None,
            );
            let mut columns: Vec<arrow::array::ArrayRef> = vec![Arc::new(images)];
            if schema.fields().len() == 2 {
                columns.push(Arc::new(labels.finish()));
            }
            RecordBatch::try_new(schema.clone(), columns)
        })
    }
}

fn visible_directories(root: &Path) -> DataResult<Vec<String>> {
    let mut directories = class_directories(root)?;
    directories.retain(|name| !name.starts_with('.'));
    Ok(directories)
}

fn direct_images(root: &Path) -> DataResult<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file()
            && !entry.file_name().to_string_lossy().starts_with('.')
            && is_image_path(&path)
        {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

fn split_name(name: &str) -> Option<&'static str> {
    match name {
        "train" | "training" => Some("train"),
        "val" | "valid" | "validation" | "dev" => Some("validation"),
        "test" | "testing" => Some("test"),
        _ => None,
    }
}

fn image_fields() -> Fields {
    vec![
        Field::new("bytes", DataType::Binary, true),
        Field::new("path", DataType::Utf8, true),
    ]
    .into()
}

fn image_schema(classes: &[String]) -> SchemaRef {
    let mut fields = vec![Field::new("image", DataType::Struct(image_fields()), false)];
    let mut features = json!({"image": {"_type": "Image"}});
    if !classes.is_empty() {
        fields.push(Field::new("label", DataType::Int64, false));
        features["label"] = json!({"_type": "ClassLabel", "names": classes});
    }
    let metadata = json!({"info": {"features": features}});
    Arc::new(Schema::new_with_metadata(
        fields,
        HashMap::from([("huggingface".into(), metadata.to_string())]),
    ))
}
