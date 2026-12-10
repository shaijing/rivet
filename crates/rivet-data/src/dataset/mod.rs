pub mod arrow;
pub mod bundle;
pub mod catalog;
pub mod download;
pub mod image_folder;
pub mod manifest;
pub mod memory;
mod network;
mod prepare;
pub mod publish;
mod remote;
mod selection;
pub mod source;
mod storage;

#[cfg(feature = "lance")]
pub mod lance;

pub use prepare::{PreparedFormat, PreparedWriter, convert_files};

pub use bundle::{DatasetBundle, DatasetLoadResult};
pub use catalog::{DatasetEntry, dataset_deletion_paths, delete_dataset, list_datasets};
pub use download::{
    DownloadFormat, DownloadOptions, TorchDatasetProvider, dataset_cache_dir, download_dataset,
    download_dataset_with_torch, download_memory_dataset, is_remote_dataset,
    load_remote_arrow_into_memory, prepare_downloaded_path, prepare_local_dataset,
    prepare_remote_dataset,
};
pub use manifest::{
    ClassLabelFeature, DATASET_ORIGIN_KEY, DatasetManifest, Feature, ImageFeature,
    ImageRepresentation, MANIFEST_FILE_NAME, SplitManifest, manifest_path,
};
pub use memory::MemoryDataset;
pub use publish::{
    HubPublishOptions, HubSharding, S3PublishOptions, prepare_hub_dataset,
    prepare_hub_dataset_with_sharding, publish_to_s3, push_to_hub, upload_dataset,
};
pub use selection::DataFiles;
pub use source::{AccessPattern, Dataset, Source, SourceCapabilities};

/// Transitional aliases for the pre-P9 dataset namespace.
///
/// Arrow-backed implementation types are canonical under [`arrow`]. Keep
/// these aliases for one migration window so downstream crates can move
/// without an abrupt break; new code should use `dataset::arrow::{...}`.
#[deprecated(note = "use rivet_data::dataset::arrow::ArrowRow instead")]
pub use arrow::ArrowRow;
#[deprecated(note = "use rivet_data::dataset::arrow::MmapArrowTable instead")]
pub use arrow::MmapArrowTable;
