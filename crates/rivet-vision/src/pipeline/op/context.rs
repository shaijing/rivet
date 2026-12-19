use std::sync::LazyLock;

use rivet_core::{Generator, Result, Tensor, random::mix_u64};
use rivet_data::random::{OpKey, RandomContext, RandomDomain, SampleKey};
use rivet_xla::JitCache;

// No seed or key values in the specialization. Only ID specs and the number
// of requested operator streams affect this program's signature.
static STATES: LazyLock<JitCache<()>> = LazyLock::new(JitCache::default);

pub(crate) fn derive_states(inputs: &[Tensor]) -> Result<Vec<Tensor>> {
    let prefix = inputs[0].rng_mix()?.bitwise_xor(&inputs[1])?.rng_mix()?;
    inputs[2..]
        .iter()
        .map(|key| prefix.bitwise_xor(key)?.rng_mix())
        .collect()
}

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
        Ok(Self::batch_states_many(random, samples, &[op_key])?.remove(0))
    }

    /// Derive independent streams in `keys` order with a common sample prefix.
    /// Concrete calls use one cached executable. Under an outer trace the
    /// same operations are inlined and the supplied context is captured.
    pub fn batch_states_many(
        random: RandomContext,
        samples: &Tensor,
        keys: &[OpKey],
    ) -> Result<Vec<Tensor>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut inputs = Vec::with_capacity(keys.len() + 2);
        inputs.push(samples.clone());
        let seed = random.domain_seed(RandomDomain::Transform);
        inputs.push(Tensor::rng_state(seed, samples.device())?);
        for key in keys {
            inputs.push(Tensor::rng_state(mix_u64(key.as_u64()), samples.device())?);
        }
        if samples.is_tracer() {
            return derive_states(&inputs);
        }
        let (states, ()) = STATES.run(&inputs, |args| Ok((derive_states(args)?, ())))?;
        Ok(states)
    }

    pub fn stream(&self, op_key: OpKey) -> Generator {
        self.random.stream(self.sample_key, op_key)
    }
}

#[cfg(test)]
mod tests {
    use rivet_core::Device;
    use rivet_xla::XlaClient;

    use crate::pipeline::op::context::*;

    #[test]
    fn batch_streams_share_one_program_across_epoch_seed_and_key_changes() -> Result<()> {
        let ids = [-1_i64, 1, 1, 0, i64::MIN];
        let samples = Tensor::from_slice(&ids, ids.len(), &Device::Cpu)?;
        let before = STATES.cache_info();
        for (epoch, seed, occurrence) in
            [(0, 42, 0), (1, 42, 0), (2, u64::MAX, 1), (u64::MAX, 0, 2)]
        {
            let keys = [
                OpKey::from_parts("RandomCrop", occurrence),
                OpKey::from_parts("RandomHorizontalFlip", 0),
            ];
            let random = RandomContext::new(seed).with_epoch(epoch);
            let submits = XlaClient::thread_execute_count();
            let states = SampleContext::batch_states_many(random, &samples, &keys)?;
            assert_eq!(XlaClient::thread_execute_count() - submits, 1);
            assert_eq!(states.len(), keys.len());
            for (state, key) in states.iter().zip(keys) {
                let expected =
                    ids.map(|id| random.stream(SampleKey::from_u64(id as u64), key).state() as i64);
                assert_eq!(state.to_vec::<i64>()?, expected);
            }
        }
        let after = STATES.cache_info();
        assert_eq!(after.misses - before.misses, 1);
        assert_eq!(after.hits - before.hits, 3);
        Ok(())
    }
}
