//! Tensor distributions consume the shared core generator in logical order.
use super::element::ReduceElement;
use super::{OpParams, special};
use crate::tensor::Tensor;
use crate::tensor::ops::Eager;
use crate::{DType, Device, Error, Generator, Result, Shape};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Sampling;
    382: RngRand => Tensor::rng_rand, Composite, Fixed(1) -> Pair [shape, dtype] => special, NoKernel jvp(Zero) ir(RngFloat "rivet.rng_rand") lowering(HostFfi);
    383: RngRandn => Tensor::rng_randn, Composite, Fixed(1) -> Pair [shape, dtype] => special, NoKernel jvp(Zero) ir(RngFloat "rivet.rng_randn") lowering(HostFfi);
    384: RngRandint => Tensor::rng_randint, Composite, Fixed(1) -> Pair [low, high, shape, dtype] => special, NoKernel jvp(Zero) ir(RngInteger "rivet.rng_randint") lowering(HostFfi);
    385: RngRandperm => Tensor::rng_randperm, Composite, Fixed(1) -> Pair [n] => special, NoKernel jvp(Zero) ir(Count "rivet.rng_randperm") lowering(HostFfi);
    386: RngMultinomial => Tensor::rng_multinomial, Composite, Fixed(2) -> Pair [samples, replacement] => special, NoKernel jvp(Zero) ir(Multinomial "rivet.rng_multinomial") lowering(HostFfi);
    114: RandPerm => Tensor::randperm, Factory, Fixed(0) -> Tensor [n, device, rng] => factory, random jvp(Independent);
    120: Categorical => Tensor::categorical, Composite, Fixed(1) -> Tensor [rng] => special, NoKernel jvp(Zero);
    121: Multinomial => Tensor::multinomial, Kernel, Fixed(1) -> Tensor [samples, replacement, rng] => special, random jvp(Zero);
    127: RandInt => Tensor::randint, Factory, Fixed(0) -> Tensor [low, high, shape, dtype, device, rng] => factory, random jvp(Independent);
    136: Rand => Tensor::rand, Factory, Fixed(0) -> Tensor [shape, dtype, device, rng] => factory, random jvp(Independent);
    137: Randn => Tensor::randn, Factory, Fixed(0) -> Tensor [shape, dtype, device, rng] => factory, random jvp(Independent);
    138: RandLike => Tensor::rand_like, Factory, Fixed(1) -> Tensor [rng] => preserve, random jvp(Zero);
    139: RandnLike => Tensor::randn_like, Factory, Fixed(1) -> Tensor [rng] => preserve, random jvp(Zero);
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

    pub(crate) fn host_rand(
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Generator,
    ) -> Result<Self> {
        let bits = Self::uniform_bits(dtype, "rand")?;
        Self::generate_float(shape.into(), dtype, device, || rng.uniform(bits))
    }

    pub fn randn(
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Generator,
    ) -> Result<Self> {
        bind(primitives::Randn, (), (shape, dtype, device, rng))
    }

    pub(crate) fn host_randn(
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

    pub(crate) fn host_randint(
        low: i128,
        high: i128,
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Generator,
    ) -> Result<Self> {
        let shape = shape.into();
        let len = shape.checked_elem_count()?;
        let width = Self::randint_width(low, high, dtype)?;
        macro_rules! generate {
            ($t:ty) => {{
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

    /// Fisher-Yates permutation of 0..n, on CPU matching rivet-data for the same seed.
    pub fn randperm(n: usize, device: &Device, rng: &mut Generator) -> Result<Self> {
        bind(primitives::RandPerm, (), (n, device, rng))
    }

    pub(crate) fn host_randperm(n: usize, device: &Device, rng: &mut Generator) -> Result<Self> {
        let end = i64::try_from(n).map_err(|_| Error::ShapeElementCountOverflow)?;
        let mut result = Self::arange(0i64, end, device)?
            .try_into_exclusive()
            .map_err(|_| Error::StorageAliasConflict { op: "randperm" })?;
        let (storage, _) = result.storage_and_layout_mut();
        let indices = storage.as_mut_slice::<i64>()?;
        rng.shuffle(indices);
        Ok(result.into_tensor())
    }

    /// Draw one class per final-axis row and remove the class axis.
    pub fn categorical(&self, rng: &mut Generator) -> Result<Self> {
        bind(primitives::Categorical, [self], rng)
    }

    pub(crate) fn multinomial_shape(&self, samples: usize, replacement: bool) -> Result<Shape> {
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
        Ok(shape.into())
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

    pub(crate) fn host_multinomial(
        &self,
        samples: usize,
        replacement: bool,
        rng: &mut Generator,
    ) -> Result<Self> {
        let shape = self.multinomial_shape(samples, replacement)?;
        let (&width, batch) = self.dims().split_last().expect("validated rank");
        let mut local = rng.clone();
        let result = Self::from_exact_writer::<i64, _, _>(shape, self.device(), |out| {
            if samples == 0 || batch.contains(&0) {
                return Ok(());
            }
            if width - 1 > i64::MAX as usize {
                return Err(Error::ShapeElementCountOverflow);
            }
            let step = self.stride()?[batch.len()];
            let mut weights = Vec::new();
            weights
                .try_reserve_exact(width)
                .map_err(|_| Error::ShapeElementCountOverflow)?;
            self.with_storage(|storage, layout| {
                numeric_type!(self.dtype(), |T| {
                    let data = storage.as_slice::<T>()?;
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
            let draw = rng.next_f64() * sum;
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

impl<S: Into<Shape>> Eager<(), (S, DType, &Device, &mut Generator)> for primitives::Rand {
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (shape, dtype, device, rng): (S, DType, &Device, &mut Generator),
    ) -> Result<Self::Output> {
        special::random::<special::Rand>(
            device,
            &[],
            &OpParams::Factory {
                shape: shape.into(),
                dtype,
                device: device.clone(),
            },
            rng,
        )
    }
}

impl<S: Into<Shape>> Eager<(), (S, DType, &Device, &mut Generator)> for primitives::Randn {
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (shape, dtype, device, rng): (S, DType, &Device, &mut Generator),
    ) -> Result<Self::Output> {
        special::random::<special::Randn>(
            device,
            &[],
            &OpParams::Factory {
                shape: shape.into(),
                dtype,
                device: device.clone(),
            },
            rng,
        )
    }
}

impl Eager<[&Tensor; 1], &mut Generator> for primitives::RandLike {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], rng: &mut Generator) -> Result<Self::Output> {
        special::random::<special::RandLike>(this.device(), &[this], &OpParams::None, rng)
    }
}

impl Eager<[&Tensor; 1], &mut Generator> for primitives::RandnLike {
    type Output = Tensor;

    fn eager(self, [this]: [&Tensor; 1], rng: &mut Generator) -> Result<Self::Output> {
        special::random::<special::RandnLike>(this.device(), &[this], &OpParams::None, rng)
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
        special::random::<special::RandInt>(
            device,
            &[],
            &OpParams::RandInt {
                low,
                high,
                shape: shape.into(),
                dtype,
                device: device.clone(),
            },
            rng,
        )
    }
}

impl Eager<(), (usize, &Device, &mut Generator)> for primitives::RandPerm {
    type Output = Tensor;

    fn eager(
        self,
        (): (),
        (n, device, rng): (usize, &Device, &mut Generator),
    ) -> Result<Self::Output> {
        special::random::<special::RandPerm>(
            device,
            &[],
            &OpParams::RandPerm {
                n,
                device: device.clone(),
            },
            rng,
        )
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
        special::random::<special::Multinomial>(
            this.device(),
            &[this],
            &OpParams::Multinomial {
                samples,
                replacement,
            },
            rng,
        )
    }
}

/// Functional draws return (samples, next_state). All 64 bits travel as a
/// scalar i64 tensor so the state is a runtime operand even inside JIT.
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

    fn draw_with_state(
        &self,
        draw: impl FnOnce(&mut Generator) -> Result<Self>,
    ) -> Result<(Self, Self)> {
        if self.rank() != 0 || self.dtype() != DType::I64 {
            return Err(Error::InvalidArgument {
                op: "rng_state",
                reason: "expected a scalar i64 RNG state",
            });
        }
        let mut stream = Generator::new(self.to_scalar::<i64>()? as u64);
        let values = draw(&mut stream)?;
        Ok((values, Self::rng_state(stream.state(), self.device())?))
    }
}

macro_rules! state_draw {
    ($op:ident, $params:ty, $args:pat, |$rng:ident| $draw:expr) => {
        impl Eager<[&Tensor; 1], $params> for primitives::$op {
            type Output = (Tensor, Tensor);
            fn eager(self, [state]: [&Tensor; 1], $args: $params) -> Result<Self::Output> {
                state.draw_with_state(|$rng| $draw)
            }
        }
    };
}
state_draw!(RngRand, (&[usize], DType), (shape, dtype), |g| {
    Tensor::host_rand(shape, dtype, &Device::Cpu, g)
});
state_draw!(RngRandn, (&[usize], DType), (shape, dtype), |g| {
    Tensor::host_randn(shape, dtype, &Device::Cpu, g)
});
state_draw!(
    RngRandint,
    (i128, i128, &[usize], DType),
    (low, high, shape, dtype),
    |g| Tensor::host_randint(low, high, shape, dtype, &Device::Cpu, g)
);
state_draw!(RngRandperm, usize, n, |g| Tensor::host_randperm(
    n,
    &Device::Cpu,
    g
));

impl Eager<[&Tensor; 2], (usize, bool)> for primitives::RngMultinomial {
    type Output = (Tensor, Tensor);
    fn eager(
        self,
        [state, weights]: [&Tensor; 2],
        (samples, replacement): (usize, bool),
    ) -> Result<Self::Output> {
        if state.device() != weights.device() {
            return Err(Error::DeviceMismatch);
        }
        state.draw_with_state(|g| weights.host_multinomial(samples, replacement, g))
    }
}
