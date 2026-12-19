//! Trace one image function and map it over the leading axis. Only semantic
//! operators and their constants identify the function. JIT specializes it
//! for input specs, including short final batches and the destination device.
use std::sync::{Arc, LazyLock};

use rivet_core::{
    DType, Device, Error, Result, Tensor, backend::xla::cache::Cache, random::mix_u64, vmap,
};
use rivet_data::random::{OpKey, RandomContext, RandomDomain};
use rivet_xla::JitCache;

use crate::errors::{VisionResult, invalid_argument, invalid_shape};
use crate::pipeline::op::{ImageOp, derive_states};
use crate::sample::image::{ImageAxisOrder, ImageBatch};
use crate::transforms::{FlipDirection, NormalizeConfig, PaddingMode, tensor};

#[derive(Clone, PartialEq, Eq)]
enum Step {
    Crop {
        start: Option<[usize; 2]>,
        size: [usize; 2],
    },
    Pad([usize; 4]),
    Flip(FlipDirection),
    RandomCrop {
        size: [usize; 2],
        padding: usize,
    },
    RandomHorizontalFlip(u64),
    // Compare floating-point constants by bits, including signed zero.
    Normalize(Vec<u32>, Vec<u32>),
    ToFloat,
    Layout(ImageAxisOrder),
}

impl Step {
    fn lower(op: &ImageOp) -> Option<Self> {
        Some(match op {
            ImageOp::RandomCrop(c)
                if c.padding_sides.is_none()
                    && !c.pad_if_needed
                    && c.fill == [0.]
                    && c.padding_mode == PaddingMode::Constant =>
            {
                Self::RandomCrop {
                    size: [c.height as usize, c.width as usize],
                    padding: c.padding as usize,
                }
            }
            ImageOp::RandomHorizontalFlip(c) => Self::RandomHorizontalFlip(c.probability.to_bits()),
            ImageOp::Flip(c) => Self::Flip(c.direction),
            ImageOp::Crop(c) => Self::Crop {
                start: Some([c.y as usize, c.x as usize]),
                size: [c.height as usize, c.width as usize],
            },
            ImageOp::CenterCrop(c) => Self::Crop {
                start: None,
                size: [c.height as usize, c.width as usize],
            },
            ImageOp::Pad(c)
                if c.mode == PaddingMode::Constant
                    && c.value == 0.
                    && c.fill_channels.is_none() =>
            {
                Self::Pad([
                    c.top as usize,
                    c.bottom as usize,
                    c.left as usize,
                    c.right as usize,
                ])
            }
            ImageOp::Normalize(c) => Self::Normalize(
                c.mean.iter().map(|v| v.to_bits()).collect(),
                c.std.iter().map(|v| v.to_bits()).collect(),
            ),
            ImageOp::ConvertImageDtype(c) if c.dtype == DType::F32 => Self::ToFloat,
            ImageOp::Layout(c) => Self::Layout(c.axis_order),
            _ => return None,
        })
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Program {
    order: ImageAxisOrder,
    steps: Vec<Step>,
    keys: Vec<OpKey>,
}

static PROGRAMS: LazyLock<Cache<Program, JitCache<ImageAxisOrder>>> = LazyLock::new(Cache::new);

#[derive(Clone)]
pub(crate) struct Fusion {
    program: Arc<Program>,
    jit: Arc<JitCache<ImageAxisOrder>>,
}

impl Fusion {
    pub(crate) fn supports(op: &ImageOp) -> bool {
        Step::lower(op).is_some()
    }

    pub(crate) fn new(ops: &[(ImageOp, Option<OpKey>)], order: ImageAxisOrder) -> Option<Self> {
        if ops.is_empty() {
            return None;
        }
        let mut program = Program {
            order,
            steps: Vec::with_capacity(ops.len()),
            keys: vec![],
        };
        for (op, key) in ops {
            let step = Step::lower(op)?;
            if matches!(
                step,
                Step::RandomCrop { .. } | Step::RandomHorizontalFlip(_)
            ) {
                program.keys.push((*key)?);
            }
            program.steps.push(step);
        }
        let jit = PROGRAMS
            .get(&program, || {
                Ok::<_, std::convert::Infallible>(JitCache::default())
            })
            .unwrap();
        Some(Self {
            program: Arc::new(program),
            jit,
        })
    }

    pub(crate) fn run(
        &self,
        batch: ImageBatch,
        indices: &[usize],
        random: RandomContext,
        device: &Device,
    ) -> VisionResult<ImageBatch> {
        if batch.axis_order != self.program.order
            || batch.images.rank() != 4
            || batch.images.dims()[0] != indices.len()
        {
            return Err(invalid_shape(
                "image batch does not match the mapped tensor program",
            ));
        }
        // Every supported operation preserves the channel count. Report
        // worker validation errors before launching or tracing the program.
        let channels = batch.images.dims()[if batch.axis_order == ImageAxisOrder::Hwc {
            3
        } else {
            1
        }];
        for step in &self.program.steps {
            match step {
                Step::Normalize(mean, _) if mean.len() != 1 && mean.len() != channels => {
                    return Err(invalid_argument(format!(
                        "normalize mean/std length must be 1 or channel count {channels}, got {}",
                        mean.len()
                    )));
                }
                Step::RandomCrop { .. } if channels != 3 => {
                    return Err(invalid_argument("random_crop requires uint8 HWC RGB input"));
                }
                _ => {}
            }
        }
        let mut inputs = vec![batch.images.to_device(device)?];
        if !self.program.keys.is_empty() {
            // Combine the two small CUDA transfers. A distinct input length
            // specializes the program to return a dense label buffer. Leave
            // device-resident labels and CPU batches in their original storage.
            let pack_labels = !device.is_cpu()
                && batch.labels.device().is_cpu()
                && batch.labels.dtype() == DType::I64
                && batch.labels.dims() == [indices.len()]
                && batch.labels.is_contiguous();
            let mut ids = Vec::with_capacity(1 + indices.len() * if pack_labels { 2 } else { 1 });
            ids.push(random.domain_seed(RandomDomain::Transform) as i64);
            ids.extend(indices.iter().map(|&i| i as i64));
            if pack_labels {
                batch.labels.with_cpu_slice::<i64, _>(|values, layout| {
                    let (lo, hi) = layout
                        .contiguous_offsets()
                        .ok_or(Error::StorageOutOfBounds)?;
                    ids.extend_from_slice(values.get(lo..hi).ok_or(Error::StorageOutOfBounds)?);
                    Ok(())
                })?;
            }
            inputs.push(Tensor::from_slice(&ids, ids.len(), device)?);
        }
        let (mut outputs, axis_order) = self
            .jit
            .run(&inputs, |xs| self.program.trace(xs))
            .map_err(Error::from)?;
        Ok(ImageBatch {
            images: outputs.remove(0),
            labels: match outputs.pop() {
                Some(labels) => labels,
                None => batch.labels.to_device(device)?,
            },
            axis_order,
        })
    }
}

impl Program {
    fn trace(&self, xs: &[Tensor]) -> Result<(Vec<Tensor>, ImageAxisOrder)> {
        let mut args = vec![xs[0].clone()];
        if let Some(ids) = xs.get(1) {
            let mut params = vec![ids.narrow(0, 1, xs[0].dims()[0])?, ids.get(0)?];
            for key in &self.keys {
                params.push(Tensor::rng_state(mix_u64(key.as_u64()), ids.device())?);
            }
            args.extend(derive_states(&params)?);
        }
        let mut order = self.order;
        let output = vmap(
            |samples: &Vec<Tensor>| {
                let mut x = samples[0].clone();
                let mut states = samples[1..].iter();
                for step in &self.steps {
                    let axis = usize::from(order == ImageAxisOrder::Chw);
                    x = match step {
                        Step::RandomCrop { size, padding } => {
                            if x.dtype() != DType::U8
                                || order != ImageAxisOrder::Hwc
                                || x.dims()[2] != 3
                            {
                                return Err(Error::KernelArgument(
                                    "random_crop requires uint8 HWC RGB input".into(),
                                ));
                            }
                            tensor::random_crop(&x, states.next().unwrap(), *size, *padding, order)?
                                .0
                        }
                        Step::RandomHorizontalFlip(p) => {
                            tensor::random_horizontal_flip(
                                &x,
                                states.next().unwrap(),
                                f64::from_bits(*p),
                                order,
                            )?
                            .0
                        }
                        Step::Flip(dir) => tensor::flip(&x, *dir, None, order)?,
                        Step::Pad([top, bottom, left, right]) => x
                            .pad_with_zeros(axis, *top, *bottom)?
                            .pad_with_zeros(axis + 1, *left, *right)?,
                        Step::Crop { start, size } => {
                            for i in 0..2 {
                                let n = x.dims()[axis + i];
                                // Center crop pads symmetrically, then rounds a
                                // half-pixel center offset to the nearest even.
                                let (offset, before, after) = if let Some(origin) = start {
                                    let end = origin[i]
                                        .checked_add(size[i])
                                        .ok_or(Error::RangeOverflow)?;
                                    (origin[i], 0, end.saturating_sub(n))
                                } else {
                                    let pad = size[i].saturating_sub(n);
                                    let d = n.saturating_sub(size[i]);
                                    (d / 2 + usize::from(d % 4 == 3), pad / 2, pad - pad / 2)
                                };
                                if before != 0 || after != 0 {
                                    x = x.pad_with_zeros(axis + i, before, after)?;
                                }
                                x = x.narrow(axis + i, offset, size[i])?;
                            }
                            x
                        }
                        Step::Normalize(mean, std) => {
                            let floats =
                                |bits: &[u32]| bits.iter().copied().map(f32::from_bits).collect();
                            tensor::normalize(
                                &x,
                                &NormalizeConfig::new(floats(mean), floats(std)),
                                order,
                            )?
                        }
                        Step::ToFloat => tensor::to_float(&x)?,
                        Step::Layout(to) => {
                            let y = tensor::layout(&x, order, *to)?;
                            order = *to;
                            y
                        }
                    };
                }
                Ok(x)
            },
            &args,
        )?;
        let mut outputs = vec![output];
        let rows = xs[0].dims()[0];
        if let Some(metadata) = xs.get(1)
            && metadata.dims()[0] > 1 + rows
        {
            outputs.push(metadata.narrow(0, 1 + rows, rows)?);
        }
        Ok((outputs, order))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rivet_core::{DType, Device, Tensor};
    use rivet_data::random::{OpKey, RandomContext};

    use crate::pipeline::fusion::Fusion;
    use crate::pipeline::op::{ImageOp, SampleContext};
    use crate::sample::image::{DecodedSample, ImageAxisOrder::*, ImageBatch, ImageSample};
    use crate::transforms::{
        ConvertImageDtypeConfig, LayoutConfig, NormalizeConfig, RandomCropConfig,
        RandomHorizontalFlipConfig,
    };

    #[test]
    fn streams_follow_sample_and_epoch_without_retracing() {
        let ops = [
            (
                ImageOp::RandomCrop(RandomCropConfig::new(3, 2, 1)),
                Some(OpKey::from_parts("RandomCrop", 0)),
            ),
            (
                ImageOp::RandomHorizontalFlip(RandomHorizontalFlipConfig::new(0.5)),
                Some(OpKey::from_parts("RandomHorizontalFlip", 0)),
            ),
        ];
        let fusion = Fusion::new(&ops, Hwc).unwrap();
        let ids = [8, 1, 8, 3];
        let images = Tensor::from_vec((0..144u8).collect(), (4, 3, 4, 3), &Device::Cpu).unwrap();
        for epoch in [0, 5] {
            let random = RandomContext::new(13).with_epoch(epoch);
            let batch = ImageBatch {
                images: images.clone(),
                labels: Tensor::from_slice(&[0i64, 1, 2, 3], 4, &Device::Cpu).unwrap(),
                axis_order: Hwc,
            };
            let result = fusion.run(batch, &ids, random, &Device::Cpu).unwrap();
            for (i, id) in ids.iter().enumerate() {
                let ctx = SampleContext::with_random(*id, random);
                let mut sample = ImageSample::Decoded(DecodedSample {
                    image: images.get(i).unwrap(),
                    label: i as i64,
                });
                for (op, _) in &ops {
                    sample = op.apply(sample, &ctx, Hwc).unwrap();
                }
                let expected = sample.into_decoded().unwrap().image;
                assert_eq!(
                    expected.to_vec::<u8>().unwrap(),
                    result.images.get(i).unwrap().to_vec::<u8>().unwrap()
                );
            }
        }
        assert_eq!(fusion.jit.cache_info().compilations, 1);
        assert!(Arc::ptr_eq(
            &fusion.jit,
            &Fusion::new(&ops, Hwc).unwrap().jit
        ));
    }

    #[test]
    fn normalization_preserves_distinct_byte_and_float_paths() {
        check_normalization(Device::Cpu);
    }

    #[test]
    #[ignore = "requires rivet-xla/cuda-13 and a PJRT CUDA device"]
    fn cuda_fused_preprocessing_matches_worker_within_tolerance() {
        check_normalization(Device::Cuda(0));
    }

    fn check_normalization(device: Device) {
        let cfg = NormalizeConfig::new(vec![0.4914, 0.4822, 0.4465], vec![0.2470, 0.2435, 0.2616]);
        let pixels = (0..=255u8).flat_map(|x| [x; 3]).collect::<Vec<_>>();
        let images = Tensor::from_vec(pixels, (1, 16, 16, 3), &Device::Cpu).unwrap();
        for float in [true, false] {
            let mut ops = vec![
                (
                    ImageOp::RandomCrop(RandomCropConfig::new(16, 16, 0)),
                    Some(OpKey::from_parts("RandomCrop", 0)),
                ),
                (
                    ImageOp::RandomHorizontalFlip(RandomHorizontalFlipConfig::new(1.)),
                    Some(OpKey::from_parts("RandomHorizontalFlip", 0)),
                ),
            ];
            if float {
                ops.push((
                    ImageOp::ConvertImageDtype(ConvertImageDtypeConfig::new(DType::F32)),
                    None,
                ));
            }
            ops.push((ImageOp::Layout(LayoutConfig::new(Chw)), None));
            ops.push((ImageOp::Normalize(cfg.clone()), None));
            let fusion = Fusion::new(&ops, Hwc).unwrap();
            let batch = ImageBatch {
                images: images.clone(),
                labels: Tensor::from_slice(&[1i64], 1, &Device::Cpu).unwrap(),
                axis_order: Hwc,
            };
            let result = fusion
                .run(batch, &[42], RandomContext::new(2), &device)
                .unwrap();
            assert_eq!(result.images.device(), &device);
            assert_eq!(result.labels.device(), &device);
            let vals = result
                .images
                .to_device(&Device::Cpu)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(result.axis_order, Chw);
            let expected = (0..768)
                .map(|i| {
                    let c = i / 256;
                    let v = ((i % 256) ^ 15) as f32; // Horizontal flip on 16-wide rows.
                    if float {
                        (v / 255. - cfg.mean[c]) / cfg.std[c]
                    } else {
                        v * (1. / (255. * cfg.std[c])) - cfg.mean[c] / cfg.std[c]
                    }
                })
                .collect::<Vec<_>>();
            crate::pipeline::tests::assert_f32_close(vals, expected);
        }
    }
}
