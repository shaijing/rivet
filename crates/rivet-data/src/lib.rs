#![deny(clippy::unwrap_used)]

pub mod dataset;
pub mod errors;
pub mod random;
pub mod sampler;

pub use crate::dataset::{
    Dataset, DatasetBundle, DatasetLoadResult, DatasetManifest, MANIFEST_FILE_NAME, MemoryDataset,
    Source, SplitManifest,
};
pub use crate::errors::{DataError, DataResult};
pub use crate::random::{OpKey, RandomContext, RandomDomain, SampleKey};
pub use crate::sampler::{IndexSampler, SamplerPlan};
