//! Deterministic SplitMix64 streams compatible with rivet-data's V1 sampler.
//! Draws follow logical order and never depend on Rayon scheduling.
use super::Tensor;
use crate::cpu_backend::utils::ReduceElement;
use crate::{DType, Device, Error, Result, Shape, WithDType};

// These constants also appear in rivet-data's random::{mix,stream}. Keep
// rivet-core independent of dataset I/O and check compatibility in tests.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

const TENSOR_DOMAIN: u64 = 0x5445_4E53_4F52_0101;

fn combine(seed: u64, value: u64) -> u64 {
    mix(seed ^ mix(value))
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

    /// Start at the V1 tensor seed of a Rivet data epoch.
    pub fn for_epoch(seed: u64, epoch: u64) -> Self {
        Self::new(combine(combine(combine(1, seed), TENSOR_DOMAIN), epoch))
    }

    pub fn from_entropy() -> Result<Self> {
        getrandom::u64()
            .map(Self::new)
            .map_err(|_| Error::RandomSeedUnavailable)
    }

    pub const fn state(&self) -> u64 {
        self.state
    }

    pub fn set_state(&mut self, state: u64) {
        self.state = state;
    }

    /// Derive a child stream from the current state and a stable logical ID.
    /// The parent is unchanged. Use sample IDs rather than worker IDs.
    pub fn fork(&self, stream: u64) -> Self {
        Self::new(combine(self.state ^ TENSOR_DOMAIN, stream))
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.state)
    }

    fn uniform(&mut self, bits: u32) -> f64 {
        (self.next() >> (64 - bits)) as f64 / (1u64 << bits) as f64
    }

    fn normal(&mut self) -> f64 {
        // Two draws per value, with no hidden spare variate in the state.
        let radius = libm::sqrt(-2.0 * libm::log1p(-self.uniform(53)));
        radius * libm::cos(std::f64::consts::TAU * self.uniform(53))
    }

    fn below(&mut self, upper: u64) -> u64 {
        // A width of 2^64 wraps to zero and uses the entire word.
        if upper == 0 {
            return self.next();
        }
        let threshold = upper.wrapping_neg() % upper;
        loop {
            let x = self.next();
            if x >= threshold {
                return x % upper;
            }
        }
    }
}

impl Tensor {
    /// Uniform values in [0, 1). Use no more bits than the output precision
    /// so that rounding a half-precision result cannot produce one.
    pub fn rand(
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Generator,
    ) -> Result<Self> {
        let bits = match dtype {
            DType::BF16 => 8,
            DType::F16 => 11,
            DType::F32 => 24,
            DType::F64 => 53,
            _ => return Err(Error::UnsupportedDTypeForOp { op: "rand", dtype }),
        };
        Self::generate_float(shape.into(), dtype, device, || rng.uniform(bits))
    }

    pub fn randn(
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Generator,
    ) -> Result<Self> {
        if !dtype.is_float() {
            return Err(Error::UnsupportedDTypeForOp { op: "randn", dtype });
        }
        Self::generate_float(shape.into(), dtype, device, || rng.normal())
    }

    fn generate_float(
        shape: Shape,
        dtype: DType,
        device: &Device,
        mut draw: impl FnMut() -> f64,
    ) -> Result<Self> {
        let len = shape.checked_elem_count()?;
        numeric_type!(dtype, |T| Self::from_exact_iter(
            (0..len).map(|_| <T as ReduceElement>::from_f64(draw())),
            shape,
            device
        ))
    }

    pub fn rand_like(&self, rng: &mut Generator) -> Result<Self> {
        Self::rand(self.shape(), self.dtype(), self.device(), rng)
    }

    pub fn randn_like(&self, rng: &mut Generator) -> Result<Self> {
        Self::randn(self.shape(), self.dtype(), self.device(), rng)
    }

    /// Uniform integers from the half-open interval [low, high).
    pub fn randint(
        low: i128,
        high: i128,
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Generator,
    ) -> Result<Self> {
        let shape = shape.into();
        let len = shape.checked_elem_count()?;
        macro_rules! generate {
            ($t:ty) => {{
                if low >= high || low < <$t>::MIN as i128 || high - 1 > <$t>::MAX as i128 {
                    return Err(Error::InvalidArgument {
                        op: "randint",
                        reason: "expected a nonempty range within the integer dtype",
                    });
                }
                let width = (high - low) as u64;
                Self::from_exact_iter(
                    (0..len).map(|_| (low + i128::from(rng.below(width))) as $t),
                    shape,
                    device,
                )
            }};
        }
        match dtype {
            DType::U8 => generate!(u8),
            DType::U32 => generate!(u32),
            DType::I16 => generate!(i16),
            DType::I32 => generate!(i32),
            DType::I64 => generate!(i64),
            _ => Err(Error::UnsupportedDTypeForOp {
                op: "randint",
                dtype,
            }),
        }
    }

    /// Fisher-Yates permutation of 0..n, matching rivet-data for the same seed.
    pub fn randperm(n: usize, device: &Device, rng: &mut Generator) -> Result<Self> {
        let end = i64::try_from(n).map_err(|_| Error::ShapeElementCountOverflow)?;
        let mut result = Self::arange(0i64, end, device)?
            .try_into_exclusive()
            .map_err(|_| Error::StorageAliasConflict { op: "randperm" })?;
        let crate::Storage::Cpu(storage) = &mut result.storage;
        let indices = i64::cpu_storage_as_mut_slice(storage)?;
        for i in (1..n).rev() {
            indices.swap(i, rng.below(i as u64 + 1) as usize);
        }
        Ok(result.into_tensor())
    }

    /// Draw one class per final-axis row and remove the class axis.
    pub fn categorical(&self, rng: &mut Generator) -> Result<Self> {
        self.multinomial(1, true, rng)?.squeeze(self.rank() - 1)
    }

    /// Sample indices from finite nonnegative weights along the last axis.
    /// Each successful draw advances the supplied stream. Errors leave it unchanged.
    pub fn multinomial(
        &self,
        samples: usize,
        replacement: bool,
        rng: &mut Generator,
    ) -> Result<Self> {
        let (&width, batch) = self.dims().split_last().ok_or(Error::InvalidRank {
            expected: 1,
            actual: 0,
        })?;
        if samples > 0 && (width == 0 || (!replacement && samples > width)) {
            return Err(Error::InvalidArgument {
                op: "multinomial",
                reason: "not enough categories",
            });
        }
        let mut shape = batch.to_vec();
        shape.push(samples);
        let mut local = rng.clone();
        let result = Self::from_exact_writer::<i64, _, _>(shape, self.device(), |out| {
            if samples == 0 || batch.contains(&0) {
                return Ok(());
            }
            if width - 1 > i64::MAX as usize {
                return Err(Error::ShapeElementCountOverflow);
            }
            let step = self.stride()[batch.len()];
            let mut weights = Vec::new();
            weights
                .try_reserve_exact(width)
                .map_err(|_| Error::ShapeElementCountOverflow)?;
            self.with_cpu_storage(|storage, layout| {
                numeric_type!(self.dtype(), |T| {
                    let data = T::cpu_storage_ref_as_slice(storage)?;
                    for base in layout.block_offsets(batch.len()) {
                        weights.clear();
                        for index in 0..width {
                            let w = ReduceElement::to_f64(data[base + index * step]);
                            if !w.is_finite() || w < 0.0 {
                                return Err(Error::InvalidArgument {
                                    op: "multinomial",
                                    reason: "weights must be finite and nonnegative",
                                });
                            }
                            if w > 0.0 {
                                weights.push((w, index as i64));
                            }
                        }
                        sample_row(&mut weights, samples, replacement, &mut local, out)?;
                    }
                    Ok(())
                })
            })
        })?;
        *rng = local;
        Ok(result)
    }
}

fn sample_row(
    weights: &mut [(f64, i64)],
    samples: usize,
    replacement: bool,
    rng: &mut Generator,
    out: &mut crate::ExactOutput<i64>,
) -> Result<()> {
    if weights.is_empty() || (!replacement && weights.len() < samples) {
        return Err(Error::InvalidArgument {
            op: "multinomial",
            reason: "not enough positive weights",
        });
    }
    if replacement {
        let max = weights.iter().map(|w| w.0).fold(0.0, f64::max);
        let mut sum = 0.0;
        for (weight, _) in weights.iter_mut() {
            sum += *weight / max;
            *weight = sum;
        }
        for _ in 0..samples {
            let draw = rng.uniform(53) * sum;
            let index = weights
                .partition_point(|w| w.0 <= draw)
                .min(weights.len() - 1);
            out.write_next(weights[index].1)?;
        }
    } else {
        // Exponential races in log space avoid over/underflow for extreme weights.
        for (weight, _) in weights.iter_mut() {
            let uniform = rng.uniform(52) + f64::EPSILON / 2.0;
            *weight = libm::log(-libm::log(uniform)) - libm::log(*weight);
        }
        let cmp = |a: &(f64, i64), b: &(f64, i64)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if samples < weights.len() {
            weights.select_nth_unstable_by(samples, cmp);
        }
        weights[..samples].sort_unstable_by(cmp);
        out.extend_exact(weights[..samples].iter().map(|w| w.1))?;
    }
    Ok(())
}
