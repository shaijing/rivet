use rivet_core::{Generator, Result, Tensor, random::mix_u64};
use rivet_data::random::{OpKey, RandomContext, RandomDomain, SampleKey};

/// Semantic random context for one logical sample.
///
/// The context does not own a shared mutable RNG stream. Each stochastic
/// operator derives an independent local stream from its semantic `OpKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleContext {
    pub sample_key: SampleKey,
    pub random: RandomContext,
}

impl SampleContext {
    pub fn new(sample_index: usize) -> Self {
        Self {
            sample_key: SampleKey::from_index(sample_index),
            random: RandomContext::new(0),
        }
    }

    pub const fn with_random(sample_index: usize, random: RandomContext) -> Self {
        Self {
            sample_key: SampleKey::from_index(sample_index),
            random,
        }
    }

    pub const fn sample_index(self) -> u64 {
        self.sample_key.as_u64()
    }

    /// Derive the initial state of each logical sample's operator stream.
    /// I64 sample IDs carry the raw SampleKey bits, including the high bit.
    /// This is the tensor form of RandomContext::stream and preserves the
    /// input shape, so it also works on scalar IDs inside vmap.
    pub fn batch_states(random: RandomContext, samples: &Tensor, op_key: OpKey) -> Result<Tensor> {
        let seed = random.domain_seed(RandomDomain::Transform);
        samples
            .rng_mix()?
            .bitwise_xor_scalar(seed as i64)?
            .rng_mix()?
            .bitwise_xor_scalar(mix_u64(op_key.as_u64()) as i64)?
            .rng_mix()
    }

    pub fn stream(&self, op_key: OpKey) -> Generator {
        self.random.stream(self.sample_key, op_key)
    }
}
