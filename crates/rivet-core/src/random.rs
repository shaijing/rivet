//! SplitMix64 draws and deterministic seed mixing.
//! A generator owns its state. Callers choose how to name independent streams.
mod key;
pub use key::RandomKey;
use std::ops::Range;

use crate::{Error, Result};

const STEP: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline]
pub const fn mix_u64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[inline]
pub const fn combine(seed: u64, value: u64) -> u64 {
    mix_u64(seed ^ mix_u64(value))
}

/// A reproducible, non-cryptographic stream. Clone or save the state to replay it.
#[derive(Debug, Clone)]
pub struct Generator {
    state: u64,
}

impl Generator {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn from_entropy() -> Result<Self> {
        let entropy = || getrandom::u64().map_err(|_| Error::RandomSeedUnavailable);
        #[cfg(feature = "autograd")]
        if crate::autograd::vmap::randomness::active() {
            use crate::autograd::checkpoint::streams;
            let seed = match streams::next("from_entropy")? {
                Some(state) => state,
                None => entropy()?,
            };
            streams::capture("from_entropy", seed);
            return Ok(Self::new(seed));
        }
        entropy().map(Self::new)
    }

    pub const fn state(&self) -> u64 {
        self.state
    }

    pub fn set_state(&mut self, state: u64) {
        self.state = state;
    }

    /// Derive a child stream from the current state and a stable logical ID.
    /// The parent is unchanged. Equal state and stream IDs replay the same draws.
    pub fn fork(&self, stream: u64) -> Self {
        Self::new(combine(self.state, stream.wrapping_add(STEP)))
    }

    #[inline]
    pub(crate) fn sample<R>(
        &mut self,
        _op: &'static str,
        f: impl FnOnce(&mut Self) -> Result<R>,
    ) -> Result<R> {
        #[cfg(feature = "autograd")]
        if crate::autograd::vmap::randomness::active() {
            return crate::autograd::vmap::randomness::sample(self, _op, f);
        }
        f(self)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        #[cfg(feature = "autograd")]
        if crate::autograd::vmap::randomness::active() {
            return crate::autograd::vmap::randomness::word(self);
        }
        self.word()
    }

    #[inline]
    fn word(&mut self) -> u64 {
        self.state = self.state.wrapping_add(STEP);
        mix_u64(self.state)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        self.uniform(24) as f32
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        self.uniform(53)
    }

    /// A Bernoulli draw. Even probabilities zero and one consume a word.
    pub fn gen_bool(&mut self, probability: f64) -> Result<bool> {
        if !(0.0..=1.0).contains(&probability) {
            return Err(Error::InvalidArgument {
                op: "gen_bool",
                reason: "probability must be finite and in [0, 1]",
            });
        }
        Ok(self.next_f64() < probability)
    }

    /// Draw uniformly from a nonempty half-open index range.
    #[inline]
    pub fn gen_range_usize(&mut self, range: Range<usize>) -> Result<usize> {
        if range.is_empty() {
            return Err(Error::InvalidArgument {
                op: "gen_range_usize",
                reason: "random range must be non-empty",
            });
        }
        Ok(range.start + self.below((range.end - range.start) as u64) as usize)
    }

    /// Unbiased in-place Fisher-Yates permutation in V1 draw order.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i as u64 + 1) as usize);
        }
    }

    #[inline]
    fn uniform(&mut self, bits: u32) -> f64 {
        unit(self.next_u64(), bits)
    }

    /// A tensor sampling kernel already entered the stream policy once
    /// for the whole operation. Keep its inner draw free of TLS lookups.
    #[inline]
    pub(crate) fn sampled_uniform(&mut self, bits: u32) -> f64 {
        unit(self.word(), bits)
    }

    pub(crate) fn normal(&mut self) -> f64 {
        // Two draws per value, with no hidden spare variate in the state.
        let radius = libm::sqrt(-2.0 * libm::log1p(-self.next_f64()));
        radius * libm::cos(std::f64::consts::TAU * self.next_f64())
    }

    #[inline]
    pub(crate) fn below(&mut self, upper: u64) -> u64 {
        // A width of 2^64 wraps to zero and uses the entire word.
        if upper == 0 {
            return self.next_u64();
        }
        let threshold = upper.wrapping_neg() % upper;
        loop {
            let x = self.next_u64();
            if x >= threshold {
                return x % upper;
            }
        }
    }
}

#[inline]
fn unit(word: u64, bits: u32) -> f64 {
    (word >> (64 - bits)) as f64 / (1u64 << bits) as f64
}

#[cfg(test)]
mod tests {
    use super::Generator;

    #[test]
    fn raw_words_and_shuffle_have_stable_golden_vectors() {
        let mut rng = Generator::new(0);
        assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        let mut items: Vec<_> = (0..10).collect();
        Generator::new(42).shuffle(&mut items);
        assert_eq!(items, [0, 9, 5, 8, 6, 4, 7, 2, 1, 3]);
    }

    #[test]
    fn invalid_draws_do_not_advance_state() {
        let mut rng = Generator::new(42);
        for p in [f64::NAN, f64::INFINITY, -1.0, 1.1] {
            assert!(rng.gen_bool(p).is_err());
        }
        assert!(rng.gen_range_usize(4..4).is_err());
        rng.shuffle(&mut [0]);
        assert_eq!(rng.state(), 42);
        assert!(!rng.gen_bool(0.).unwrap());
        assert!(rng.gen_bool(1.).unwrap());
        let mut reference = Generator::new(42);
        reference.next_u64();
        reference.next_u64();
        assert_eq!(rng.state(), reference.state());
    }

    #[test]
    fn range_sampling_is_valid_and_rejects_empty_ranges() {
        let mut stream = Generator::new(7);
        for _ in 0..100 {
            assert!(matches!(stream.gen_range_usize(3..8), Ok(value) if (3..8).contains(&value)));
        }
        assert!(stream.gen_range_usize(2..2).is_err());
    }

    #[test]
    fn float_generation_is_in_half_open_unit_interval() {
        let mut stream = Generator::new(11);
        for _ in 0..1000 {
            assert!((0.0..1.0).contains(&stream.next_f32()));
            assert!((0.0..1.0).contains(&stream.next_f64()));
        }
    }
}
