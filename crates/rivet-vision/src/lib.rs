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

pub mod sampler {
    pub(crate) use rivet_data::sampler::permute;
    pub use rivet_data::sampler::{IndexSampler, SamplerPlan};
}

pub use batch::{ImageBatchBuilder, PaddedImageBatch, pad_image_batch};
pub use cache::{
    DecodedImageMemoryDataset, DenseImageMemoryDataset, PackedImageMemoryDataset,
    VariableImageMemoryDataset,
};
pub use errors::{RivetError, RivetResult, VisionError, VisionResult};
pub use pipeline::{Compose, ImagePipeline, ImageTransform, TransformSequence};
pub use rivet_core::Generator;
pub use rivet_data::random::{
    OpKey, RNG_ALGORITHM_VERSION, RandomContext, RandomDomain, SampleKey,
};
pub use runtime::{ImageDataLoader, PrefetchedImageLoader};
pub use sample::image::{
    DecodedSample, EncodedImageSample, ImageAxisOrder, ImageBatch, ImageSample,
};
pub use source::ImageSource;

/// Stable planning domain identity used by vision payloads and value
/// properties. Other domain crates must use distinct IDs.
pub const VISION_DOMAIN_ID: rivet_plan::DomainId = rivet_plan::DomainId::new(1);
