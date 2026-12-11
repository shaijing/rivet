#![deny(clippy::unwrap_used)]

pub mod dataset;
pub mod errors;
pub mod random;
pub mod sampler;

pub use dataset::{
    Dataset, DatasetBundle, DatasetLoadResult, DatasetManifest, MANIFEST_FILE_NAME, MemoryDataset,
    Source, SplitManifest,
};
pub use errors::{DataError, DataResult};
pub use random::{OpKey, RandomContext, RandomDomain, RandomStream, SampleKey};
pub use sampler::{IndexSampler, SamplerPlan};
