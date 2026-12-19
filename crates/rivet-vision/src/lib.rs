#![deny(clippy::unwrap_used)]

//! Vision data sources, transform operators, and pipeline execution.
//!
//! Use [`api`] for common integration entry points. Implementation modules
//! separate image transforms, pipeline planning and execution, and transforms
//! for annotated images and other modalities.

pub mod api;
pub mod batch;
pub mod cache;
pub mod datasets;
pub mod errors;
pub mod pipeline;
pub mod runtime;
pub mod sample;
pub mod source;
pub mod spectrogram;
pub mod structured;
pub mod transforms;
pub mod video;
pub mod volume;

pub use crate::batch::{ImageBatchBuilder, PaddedImageBatch, pad_image_batch};
pub use crate::cache::{
    DecodedImageMemoryDataset, DenseImageMemoryDataset, PackedImageMemoryDataset,
    VariableImageMemoryDataset,
};
pub use crate::errors::{VisionError, VisionResult};
pub use crate::pipeline::{ImagePipeline, TransformSequence};
pub use crate::runtime::{ImageDataLoader, PrefetchedImageLoader};
pub use crate::sample::image::{
    DecodedSample, EncodedImageSample, ImageAxisOrder, ImageBatch, ImageSample,
};
pub use crate::source::ImageSource;

/// Stable planning domain identity used by vision payloads and value
/// properties. Other domain crates must use distinct IDs.
pub const VISION_DOMAIN_ID: crate::pipeline::graph::DomainId =
    crate::pipeline::graph::DomainId::new(1);
