//! Tensor distributions consume the shared core generator in logical order.

use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{DType, Device, Error, Generator, Result, Shape};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Sampling;
    /// Apply the SplitMix64 finalizer to each i64 word without advancing a stream.
    388: RngMix => Tensor::rng_mix, Kernel, Fixed(1) -> Tensor [] => preserve, auto jvp(Zero) batch(Elementwise) ir(Plain "rivet.rng_mix") lowering(Decomposition shared(rng_state) => rng_mix);
    382: RngRand => Tensor::rng_rand, Composite, Fixed(1) -> Pair [shape, dtype] => special jvp(Zero) batch(Random) ir(RngFloat "rivet.rng_rand") lowering(Decomposition shared(rng_state) => sample);
    383: RngRandn => Tensor::rng_randn, Composite, Fixed(1) -> Pair [shape, dtype] => special jvp(Zero) batch(Random) ir(RngFloat "rivet.rng_randn") lowering(Decomposition shared(rng_state) => sample);
    384: RngRandint => Tensor::rng_randint, Composite, Fixed(1) -> Pair [low, high, shape, dtype] => special jvp(Zero) batch(Random) ir(RngInteger "rivet.rng_randint") lowering(Decomposition shared(rng_state) => sample);
    385: RngRandperm => Tensor::rng_randperm, Composite, Fixed(1) -> Pair [n] => special jvp(Zero) batch(Random) ir(Count "rivet.rng_randperm") lowering(Decomposition shared(rng_state) => sample);
    386: RngMultinomial => Tensor::rng_multinomial, Composite, Fixed(2) -> Pair [samples, replacement] => special jvp(Zero) batch(Random) ir(Multinomial "rivet.rng_multinomial") lowering(Decomposition shared(rng_state) => sample);
    114: RandPerm => Tensor::randperm, Factory, Fixed(0) -> Tensor [n, device, rng] => factory eager(shared all) jvp(Independent);
    120: Categorical => Tensor::categorical, Composite, Fixed(1) -> Tensor [rng] => special eager(shared all) jvp(Zero);
    121: Multinomial => Tensor::multinomial, Kernel, Fixed(1) -> Tensor [samples, replacement, rng] => special eager(shared all) jvp(Zero);
    127: RandInt => Tensor::randint, Factory, Fixed(0) -> Tensor [low, high, shape, dtype, device, rng] => factory eager(shared integer) jvp(Independent);
    136: Rand => Tensor::rand, Factory, Fixed(0) -> Tensor [shape, dtype, device, rng] => factory eager(shared float) jvp(Independent);
    137: Randn => Tensor::randn, Factory, Fixed(0) -> Tensor [shape, dtype, device, rng] => factory eager(shared float) jvp(Independent);
    138: RandLike => Tensor::rand_like, Factory, Fixed(1) -> Tensor [rng] => preserve eager(shared float) jvp(Zero);
    139: RandnLike => Tensor::randn_like, Factory, Fixed(1) -> Tensor [rng] => preserve eager(shared float) jvp(Zero);
}

impl Tensor {
    pub(crate) fn uniform_bits(dtype: DType, op: &'static str) -> Result<u32> {
        Ok(match dtype {
            DType::BF16 => 8,
            DType::F16 => 11,
            DType::F32 => 24,
            DType::F64 => 53,
            _ => return Err(Error::UnsupportedDTypeForOp { op, dtype }),
        })
    }

    pub(crate) fn randint_width(low: i128, high: i128, dtype: DType) -> Result<u64> {
        let (min, max) = match dtype {
            DType::U8 => (0, u8::MAX as i128),
            DType::U32 => (0, u32::MAX as i128),
            DType::I16 => (i16::MIN as i128, i16::MAX as i128),
            DType::I32 => (i32::MIN as i128, i32::MAX as i128),
            DType::I64 => (i64::MIN as i128, i64::MAX as i128),
            _ => {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "randint",
                    dtype,
                });
            }
        };
        if low >= high || low < min || high - 1 > max {
            return Err(Error::InvalidArgument {
                op: "randint",
                reason: "expected a nonempty range within the integer dtype",
            });
        }
        Ok((high - low) as u64)
    }

    /// Uniform values in [0, 1). Use no more bits than the output precision
    /// so that rounding a half-precision result cannot produce one.
    pub fn rand(
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Generator,
    ) -> Result<Self> {
        bind(primitives::Rand, (), (shape, dtype, device, rng))
    }

    pub fn randn(
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Generator,
    ) -> Result<Self> {
        bind(primitives::Randn, (), (shape, dtype, device, rng))
    }

    pub fn rand_like(&self, rng: &mut Generator) -> Result<Self> {
        bind(primitives::RandLike, [self], rng)
    }

    pub fn randn_like(&self, rng: &mut Generator) -> Result<Self> {
        bind(primitives::RandnLike, [self], rng)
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
        bind(
            primitives::RandInt,
            (),
            (low, high, shape, dtype, device, rng),
        )
    }

    /// Fisher-Yates permutation of 0..n, on CPU matching rivet-data for the same seed.
    pub fn randperm(n: usize, device: &Device, rng: &mut Generator) -> Result<Self> {
        bind(primitives::RandPerm, (), (n, device, rng))
    }

    /// Draw one class per final-axis row and remove the class axis.
    pub fn categorical(&self, rng: &mut Generator) -> Result<Self> {
        bind(primitives::Categorical, [self], rng)
    }

    /// Sample indices from finite nonnegative weights along the last axis.
    /// Each successful draw advances the supplied stream. Errors leave it unchanged.
    pub fn multinomial(
        &self,
        samples: usize,
        replacement: bool,
        rng: &mut Generator,
    ) -> Result<Self> {
        bind(primitives::Multinomial, [self], (samples, replacement, rng))
    }
}

// Commit the mutable stream only after the state result and output transfer succeed.
fn draw(
    device: &Device,
    stream: &mut Generator,
    f: impl FnOnce(&Tensor) -> Result<(Tensor, Tensor)>,
) -> Result<Tensor> {
    if device.is_host() {
        return Err(crate::Error::UnsupportedBackendOperation {
            op: "random sampling",
        });
    }
    let state = Tensor::rng_state(stream.state(), &Device::Cpu)?;
    let (out, next) = f(&state)?;
    let next = next.to_scalar::<i64>()? as u64;
    let out = out.to_device(device)?;
    stream.set_state(next);
    Ok(out)
}

impl<S: Into<Shape>> Eager<(), (S, DType, &Device, &mut Generator)> for primitives::Rand {
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (shape, dtype, device, rng): (S, DType, &Device, &mut Generator),
    ) -> Result<Self::Output> {
        draw(device, rng, |state| state.rng_rand(shape, dtype))
    }
}

impl<S: Into<Shape>> Eager<(), (S, DType, &Device, &mut Generator)> for primitives::Randn {
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (shape, dtype, device, rng): (S, DType, &Device, &mut Generator),
    ) -> Result<Self::Output> {
        draw(device, rng, |state| state.rng_randn(shape, dtype))
    }
}

impl Eager<[&Tensor; 1], &mut Generator> for primitives::RandLike {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], rng: &mut Generator) -> Result<Self::Output> {
        draw(this.device(), rng, |state| {
            state.rng_rand(this.shape(), this.dtype())
        })
    }
}

impl Eager<[&Tensor; 1], &mut Generator> for primitives::RandnLike {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], rng: &mut Generator) -> Result<Self::Output> {
        draw(this.device(), rng, |state| {
            state.rng_randn(this.shape(), this.dtype())
        })
    }
}

impl<S: Into<Shape>> Eager<(), (i128, i128, S, DType, &Device, &mut Generator)>
    for primitives::RandInt
{
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (low, high, shape, dtype, device, rng): (i128, i128, S, DType, &Device, &mut Generator),
    ) -> Result<Self::Output> {
        draw(device, rng, |state| {
            state.rng_randint(low, high, shape, dtype)
        })
    }
}

impl Eager<(), (usize, &Device, &mut Generator)> for primitives::RandPerm {
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (n, device, rng): (usize, &Device, &mut Generator),
    ) -> Result<Self::Output> {
        draw(device, rng, |state| state.rng_randperm(n))
    }
}

impl Eager<[&Tensor; 1], &mut Generator> for primitives::Categorical {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], rng: &mut Generator) -> Result<Self::Output> {
        this.multinomial(1, true, rng)?.squeeze(this.rank() - 1)
    }
}

impl Eager<[&Tensor; 1], (usize, bool, &mut Generator)> for primitives::Multinomial {
    type Output = Tensor;

    fn eager(
        self,
        [this]: [&Tensor; 1],
        (samples, replacement, rng): (usize, bool, &mut Generator),
    ) -> Result<Self::Output> {
        draw(this.device(), rng, |state| {
            state.rng_multinomial(&this.cpu()?, samples, replacement)
        })
    }
}

/// Functional draws return (samples, next_state). All 64 bits travel as a
/// scalar i64 tensor so the state is a runtime operand even inside JIT.
/// A tensor of states runs independent streams. Its dimensions prefix the
/// sample shape and must also prefix multinomial weights.
impl Tensor {
    pub fn rng_state(seed: u64, device: &Device) -> Result<Self> {
        Self::from_slice(&[seed as i64], (), device)
    }

    pub fn rng_rand(&self, shape: impl Into<Shape>, dtype: DType) -> Result<(Self, Self)> {
        bind(primitives::RngRand, [self], (shape.into().dims(), dtype))
    }

    pub fn rng_randn(&self, shape: impl Into<Shape>, dtype: DType) -> Result<(Self, Self)> {
        bind(primitives::RngRandn, [self], (shape.into().dims(), dtype))
    }

    pub fn rng_randint(
        &self,
        low: i128,
        high: i128,
        shape: impl Into<Shape>,
        dtype: DType,
    ) -> Result<(Self, Self)> {
        Self::randint_width(low, high, dtype)?;
        bind(
            primitives::RngRandint,
            [self],
            (low, high, shape.into().dims(), dtype),
        )
    }

    pub fn rng_randperm(&self, n: usize) -> Result<(Self, Self)> {
        bind(primitives::RngRandperm, [self], n)
    }

    pub fn rng_multinomial(
        &self,
        weights: &Self,
        samples: usize,
        replacement: bool,
    ) -> Result<(Self, Self)> {
        bind(
            primitives::RngMultinomial,
            [self, weights],
            (samples, replacement),
        )
    }

    pub fn rng_categorical(&self, weights: &Self) -> Result<(Self, Self)> {
        let (draw, state) = self.rng_multinomial(weights, 1, true)?;
        Ok((draw.squeeze(draw.rank() - 1)?, state))
    }
}
impl Eager<[&Tensor; 1], (&[usize], DType)> for primitives::RngRand {
    type Output = (Tensor, Tensor);
}
impl Eager<[&Tensor; 1], (&[usize], DType)> for primitives::RngRandn {
    type Output = (Tensor, Tensor);
}
impl Eager<[&Tensor; 1], (i128, i128, &[usize], DType)> for primitives::RngRandint {
    type Output = (Tensor, Tensor);
}
impl Eager<[&Tensor; 1], usize> for primitives::RngRandperm {
    type Output = (Tensor, Tensor);
}
impl Eager<[&Tensor; 2], (usize, bool)> for primitives::RngMultinomial {
    type Output = (Tensor, Tensor);
}
