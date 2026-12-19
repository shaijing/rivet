#![deny(clippy::unwrap_used)]
#![doc = include_str!("../docs/text-pipeline.md")]

//! Text preprocessing backed by tokenizers 1.0: immutable tokenizer loading,
//! ordered encoding, truncation, padding and CPU tensor collation.

mod batch;
mod dataset;
pub mod errors;
mod noise;
mod packing;
mod pipeline;
mod records;
mod sample;
mod text_file;
mod tokenizer;

pub use crate::batch::{LabelMode, TextBatch, TextBatchDTypes};
pub use crate::dataset::{ArrowTextDataset, TextColumns};
pub use crate::errors::{TextError, TextResult};
pub use crate::noise::{TextNoise, TextNoiseKind};
pub use crate::packing::{PackingOptions, pack_encodings};
pub use crate::pipeline::{TextDataLoader, TextPipeline};
pub use crate::records::{TextRecordsDataset, TextRecordsOptions};
pub use crate::sample::{TextEncoding, TextSample};
pub use crate::text_file::{
    TextEncodingErrors, TextFileDataset, TextFileEncoding, TextFileOptions, TextSampleBy,
};
pub use crate::tokenizer::{
    EncodeOptions, Override, PaddingDirection, PaddingParams, PaddingStrategy, TextTokenizer,
    TruncationDirection, TruncationParams, TruncationStrategy,
};
