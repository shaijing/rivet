//! Tensor distributions consume the shared core generator in logical order.
use super::element::ReduceElement;
use crate::tensor::Tensor;
use crate::{DType, Device, Error, Generator, Result, Shape};

crate::tensor::ops::define_ops! { Sampling;
    114: RandPerm => Tensor::randperm, Factory, Fixed(0) -> Tensor [n, device, rng] => factory, random;
    120: Categorical => Tensor::categorical, Composite, Fixed(1) -> Tensor [rng] => special, random_method;
    121: Multinomial => Tensor::multinomial, Kernel, Fixed(1) -> Tensor [samples, replacement, rng] => special, random;
    127: RandInt => Tensor::randint, Factory, Fixed(0) -> Tensor [low, high, shape, dtype, device, rng] => factory, random;
    136: Rand => Tensor::rand, Factory, Fixed(0) -> Tensor [shape, dtype, device, rng] => factory, random;
    137: Randn => Tensor::randn, Factory, Fixed(0) -> Tensor [shape, dtype, device, rng] => factory, random;
    138: RandLike => Tensor::rand_like, Factory, Fixed(1) -> Tensor [rng] => preserve, random;
    139: RandnLike => Tensor::randn_like, Factory, Fixed(1) -> Tensor [rng] => preserve, random;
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
        let storage = &mut result.storage;
        let indices = storage.as_mut_slice::<i64>()?;
        rng.shuffle(indices);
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
