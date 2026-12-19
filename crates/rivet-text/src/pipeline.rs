use crate::errors::invalid;
use crate::{
    EncodeOptions, LabelMode, Override, PaddingParams, PaddingStrategy, TextBatch, TextBatchDTypes,
    TextError, TextNoise, TextResult, TextSample, TextTokenizer, TruncationParams,
};
use rivet_data::dataset::Dataset;
use rivet_data::dataset::memory::MemoryDataset;
use rivet_data::dataset::source::validate_indices;
use rivet_data::random::{OpKey, RandomContext, SampleKey};
use rivet_data::sampler::{IndexSampler, SamplerPlan};
use std::sync::Arc;

/// A CPU text pipeline. The tokenizer owns its internal batch parallelism;
/// source batches are pulled synchronously, in sampler order, without a second
/// pool. Each batch is padded independently, so dynamic width may vary by batch.
#[derive(Clone)]
pub struct TextPipeline {
    pub(crate) source: Arc<dyn Dataset<Item = TextSample>>,
    pub(crate) source_identity: u64,
    pub(crate) tokenizer: TextTokenizer,
    pub(crate) options: EncodeOptions,
    pub(crate) batch_size: usize,
    pub(crate) drop_last: bool,
    pub(crate) indices: Option<Vec<usize>>,
    pub(crate) shuffle_seed: Option<u64>,
    pub(crate) epoch: u64,
    pub(crate) label_mode: LabelMode,
    pub(crate) dtypes: TextBatchDTypes,
    pub(crate) noise: Option<(TextNoise, u64)>,
}
impl TextPipeline {
    pub fn new(source: Arc<dyn Dataset<Item = TextSample>>, tokenizer: TextTokenizer) -> Self {
        Self {
            source,
            source_identity: crate::tokenizer::resource_identity(),
            tokenizer,
            options: EncodeOptions::default(),
            batch_size: 32,
            drop_last: false,
            indices: None,
            shuffle_seed: None,
            epoch: 0,
            label_mode: LabelMode::Sample,
            dtypes: TextBatchDTypes::default(),
            noise: None,
        }
    }
    pub fn from_samples(samples: Vec<TextSample>, tokenizer: TextTokenizer) -> Self {
        Self::new(Arc::new(MemoryDataset::new(samples)), tokenizer)
    }
    pub fn encode_options(mut self, options: EncodeOptions) -> Self {
        self.options = options;
        self
    }
    pub fn add_special_tokens(mut self, enabled: bool) -> Self {
        self.options.add_special_tokens = enabled;
        self
    }
    pub fn truncate(mut self, max_length: usize) -> Self {
        self.options.truncation = Override::With(TruncationParams {
            max_length,
            ..Default::default()
        });
        self
    }
    pub fn truncation(mut self, params: TruncationParams) -> Self {
        self.options.truncation = Override::With(params);
        self
    }
    pub fn no_truncation(mut self) -> Self {
        self.options.truncation = Override::Off;
        self
    }
    pub fn padding(mut self, params: PaddingParams) -> Self {
        self.options.padding = Override::With(params);
        self
    }
    pub fn no_padding(mut self) -> Self {
        self.options.padding = Override::Off;
        self
    }
    pub fn batch(mut self, size: usize, drop_last: bool) -> Self {
        self.batch_size = size;
        self.drop_last = drop_last;
        self
    }
    /// Preserve the supplied order and duplicate indices, before optional shuffle.
    pub fn indices(mut self, indices: Vec<usize>) -> Self {
        self.indices = Some(indices);
        self
    }
    pub fn shuffle(mut self, seed: u64) -> Self {
        self.shuffle_seed = Some(seed);
        self
    }
    pub fn epoch(mut self, epoch: u64) -> Self {
        self.epoch = epoch;
        self
    }
    pub fn labels(mut self, mode: LabelMode) -> Self {
        self.label_mode = mode;
        self
    }
    pub fn dtypes(mut self, dtypes: TextBatchDTypes) -> Self {
        self.dtypes = dtypes;
        self
    }
    /// Set a raw-text perturbation, applied to the primary text before tokenization.
    /// The seed, epoch, source index and operation identify each sample's stream.
    pub fn noise(mut self, noise: TextNoise, seed: u64) -> Self {
        self.noise = Some((noise, seed));
        self
    }
    /// Input ID dimensions. Partial batches and variable padding have dynamic extents.
    pub fn output_shape(&self) -> TextResult<[Option<usize>; 2]> {
        if self.batch_size == 0 {
            return Err(invalid("batch size must be positive"));
        }
        self.tokenizer.validate_options(&self.options)?;
        self.dtypes.validate()?;
        let width = match self.tokenizer.padding(&self.options) {
            Some(PaddingParams {
                strategy: PaddingStrategy::Fixed(n),
                pad_to_multiple_of,
                ..
            }) => Some(crate::tokenizer::padded_length(*n, *pad_to_multiple_of)?),
            _ => None,
        };
        Ok([self.drop_last.then_some(self.batch_size), width])
    }

    pub fn explain(&self) -> TextResult<String> {
        let shape = self.output_shape()?;
        let noise = if self.noise.is_some() {
            "TextNoise -> "
        } else {
            ""
        };
        Ok(format!(
            "TextSource(id={}, rows={}, indices={:?}, shuffle={:?}, epoch={}) -> {noise}Tokenize(id={}) -> Collate(shape={shape:?}, dtype={:?}, labels={:?}) -> TextSink",
            self.source_identity,
            self.source.len(),
            self.indices.as_ref().map(Vec::len),
            self.shuffle_seed,
            self.epoch,
            self.tokenizer.identity(),
            self.dtypes.input_ids,
            self.label_mode
        ))
    }

    pub fn compile(self) -> TextResult<TextDataLoader> {
        self.output_shape()?;
        // Sequential sources avoid an O(dataset length) index allocation.
        let sampler_plan = match (self.indices, self.shuffle_seed) {
            (None, None) => SamplerPlan::Sequential {
                start: 0,
                end: self.source.len(),
            },
            (indices, seed) => {
                let mut indices = if let Some(indices) = indices {
                    validate_indices(&indices, self.source.len())?;
                    indices
                } else {
                    (0..self.source.len()).collect()
                };
                if let Some(seed) = seed {
                    RandomContext::new(seed)
                        .with_epoch(self.epoch)
                        .sampler_stream()
                        .shuffle(&mut indices);
                }
                SamplerPlan::Permutation { indices }
            }
        };
        let remaining = sampler_plan.len();
        Ok(TextDataLoader {
            source: self.source,
            tokenizer: self.tokenizer,
            options: self.options,
            sampler: IndexSampler::new(sampler_plan, 0),
            remaining,
            batch_size: self.batch_size,
            drop_last: self.drop_last,
            label_mode: self.label_mode,
            dtypes: self.dtypes,
            noise: self.noise.map(|(noise, seed)| {
                (
                    noise,
                    RandomContext::new(seed).with_epoch(self.epoch),
                    OpKey::from_parts(noise.name(), 0),
                )
            }),
            finished: false,
        })
    }
}
pub struct TextDataLoader {
    source: Arc<dyn Dataset<Item = TextSample>>,
    tokenizer: TextTokenizer,
    options: EncodeOptions,
    sampler: IndexSampler,
    remaining: usize,
    batch_size: usize,
    drop_last: bool,
    label_mode: LabelMode,
    dtypes: TextBatchDTypes,
    noise: Option<(TextNoise, RandomContext, OpKey)>,
    finished: bool,
}
impl TextDataLoader {
    pub fn next_batch(&mut self) -> TextResult<Option<TextBatch>> {
        if self.finished {
            return Ok(None);
        }
        let Some(indices) = self.sampler.next_indices(self.batch_size) else {
            self.finished = true;
            self.remaining = 0;
            return Ok(None);
        };
        self.remaining -= indices.len();
        if self.drop_last && indices.len() < self.batch_size {
            self.finished = true;
            return Ok(None);
        }
        let result = (|| {
            let mut samples = self.source.get_many(&indices)?;
            if samples.len() != indices.len() {
                return Err(invalid(format!(
                    "source returned {} rows for {} indices",
                    samples.len(),
                    indices.len()
                )));
            }
            if let Some((noise, context, op)) = self.noise {
                for (sample, &index) in samples.iter_mut().zip(&indices) {
                    let mut rng = context.stream(SampleKey::from_index(index), op);
                    sample.text = noise.apply(&sample.text, &mut rng)?;
                }
            }
            let padding = self.tokenizer.padding(&self.options);
            let encodings = self
                .tokenizer
                .encode_batch_unpadded(&samples, &self.options)?;
            let labels = samples
                .iter()
                .map(|sample| sample.label)
                .collect::<Vec<_>>();
            TextBatch::collate_with_options(
                &encodings,
                &labels,
                indices.clone(),
                self.label_mode,
                padding,
                self.dtypes,
            )
        })();
        match result {
            Ok(batch) => Ok(Some(batch)),
            Err(source) => {
                self.finished = true;
                self.remaining = 0;
                Err(TextError::Batch {
                    indices,
                    source: Box::new(source),
                })
            }
        }
    }
}
impl Iterator for TextDataLoader {
    type Item = TextResult<TextBatch>;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch().transpose()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let batches = if self.finished {
            0
        } else if self.drop_last {
            self.remaining / self.batch_size
        } else {
            self.remaining.div_ceil(self.batch_size)
        };
        // A failing batch produces one error and terminates iteration.
        (0, Some(batches))
    }
}
impl std::iter::FusedIterator for TextDataLoader {}
