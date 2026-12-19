use std::{collections::BTreeMap, path::Path, sync::Arc};

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};

use crate::errors::{VisionResult, invalid_argument};

pub(super) fn native_schema() -> SchemaRef {
    let fields = vec![
        Field::new("image", DataType::Binary, false),
        Field::new("label", DataType::Int32, false),
    ];
    Arc::new(Schema::new(fields))
}

pub(super) fn validate_split_name(name: &str) -> VisionResult<()> {
    let path = Path::new(name);
    if name.is_empty()
        || path.is_absolute()
        || path.components().count() != 1
        || path.file_name().and_then(|value| value.to_str()) != Some(name)
    {
        return Err(invalid_argument(format!(
            "invalid split name {name:?}; split names must be one relative path component"
        )));
    }
    Ok(())
}

pub(super) fn write_image_manifest(
    output_root: &Path,
    rows_by_split: &BTreeMap<String, usize>,
    classes: Option<&[String]>,
    extension: &str,
) -> VisionResult<()> {
    let mut features = serde_json::json!({
        "image": {
            "type": "image",
            "column": "image",
            "representation": "encoded"
        },
        "label": {
            "type": "class_label",
            "column": "label",
            "dtype": "int32"
        }
    });
    if let Some(classes) = classes {
        features["label"]["names"] = serde_json::json!(classes);
    }
    let splits = rows_by_split
        .iter()
        .map(|(name, rows)| {
            (
                name.clone(),
                serde_json::json!({
                    "uri": format!("{name}.{extension}"),
                    "num_rows": rows
                }),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    let dataset_name = output_root
        .file_name()
        .and_then(|value| value.to_str())
        .filter(|value| !value.is_empty())
        .unwrap_or("rivet-dataset");
    let manifest = serde_json::json!({
        "format_version": 2,
        "dataset": {"name": dataset_name, "modality": "image"},
        "features": features,
        "splits": splits,
        "created_by": {
            "tool": "rivet",
            "version": env!("CARGO_PKG_VERSION"),
            "source_format": "torchvision"
        }
    });
    let contents = serde_json::to_vec_pretty(&manifest)
        .map_err(|error| invalid_argument(format!("serialize dataset manifest: {error}")))?;
    std::fs::write(output_root.join("dataset.json"), contents)
        .map_err(|error| invalid_argument(format!("write dataset manifest: {error}")))?;
    Ok(())
}
