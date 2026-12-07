use super::context::SampleContext;
use super::image::{ImageOp, PipelineImageState};
use crate::errors::{RivetResult, invalid_pipeline};
use crate::sample::image::{ImageAxisOrder, ImageSample};
use crate::transforms::{ConvertImageDtypeConfig, LayoutConfig, NormalizeConfig};
use rivet_core::DType;
use rivet_data::random::OpKey;

#[derive(Clone, Copy)]
pub struct BatchConfig {
    pub size: usize,
    pub drop_last: bool,
}

impl BatchConfig {
    /// Raw configuration; pipeline compilation validates it.
    pub fn new(size: usize, drop_last: bool) -> Self {
        Self { size, drop_last }
    }

    pub fn validate(&self) -> RivetResult<()> {
        if self.size == 0 {
            return Err(crate::errors::invalid_argument(
                "batch size must be greater than 0",
            ));
        }

        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct CompiledNormalize {
    pub(crate) config: NormalizeConfig,
    pub(crate) input_layout: ImageAxisOrder,
}

impl CompiledNormalize {
    pub(crate) fn into_rgb_sample_kernel(self) -> SampleKernel {
        let table = std::array::from_fn(|channel| {
            let index = if self.config.mean.len() == 1 {
                0
            } else {
                channel
            };
            let scale = 1.0 / (255.0 * self.config.std[index]);
            let bias = -self.config.mean[index] / self.config.std[index];
            std::array::from_fn(|value| value as f32 * scale + bias)
        });
        SampleKernel::SampleNormalizeRgb(self, std::sync::Arc::new(table))
    }

    pub(crate) fn into_to_tensor_normalize(self) -> SampleKernel {
        // Preserve the three separately rounded operations of the declared
        // F32 pipeline. The U8 affine Normalize kernel rounds differently.
        let table = std::array::from_fn(|channel| {
            let index = if self.config.mean.len() == 1 {
                0
            } else {
                channel
            };
            let mean = self.config.mean[index];
            let std = self.config.std[index];
            std::array::from_fn(|value| (value as f32 / 255.0 - mean) / std)
        });
        SampleKernel::ToTensorNormalize(self, std::sync::Arc::new(table))
    }

    #[inline(never)]
    fn apply_to_tensor_normalize(
        &self,
        sample: ImageSample,
        table: &[[f32; 256]; 3],
    ) -> RivetResult<ImageSample> {
        use rivet_core::{CpuStorageRef, Error, Tensor};

        let decoded = sample.into_decoded()?;
        let input = &decoded.image;
        if let [height, width, 3] = *input.dims()
            && let [row_stride, 3, 1] = *input.stride()
            && input.dtype() == DType::U8
        {
            let row_len = width.checked_mul(3).ok_or(Error::StorageOutOfBounds)?;
            let image = input.with_cpu_storage(|storage, layout| {
                let CpuStorageRef::U8(values) = storage else {
                    return Err(Error::UnexpectedDType {
                        expected: DType::U8,
                        actual: input.dtype(),
                    });
                };
                Tensor::from_exact_writer::<f32, _, _>(
                    [3, height, width],
                    input.device(),
                    |output| {
                        if let Some((start, end)) = layout.contiguous_offsets() {
                            let pixels = values
                                .get(start..end)
                                .ok_or(Error::StorageOutOfBounds)?
                                .chunks_exact(3);
                            let [red, green, blue] = table;
                            return output.extend_planar_rgb(pixels.map(|pixel| {
                                [
                                    red[pixel[0] as usize],
                                    green[pixel[1] as usize],
                                    blue[pixel[2] as usize],
                                ]
                            }));
                        }
                        if row_len == 0 {
                            return Ok(());
                        }
                        for (channel, lut) in table.iter().enumerate() {
                            let mut start = layout.start_offset();
                            for row in 0..height {
                                let end = start
                                    .checked_add(row_len)
                                    .ok_or(Error::StorageOutOfBounds)?;
                                let pixels =
                                    values.get(start..end).ok_or(Error::StorageOutOfBounds)?;
                                output.extend_exact(
                                    pixels
                                        .chunks_exact(3)
                                        .map(|pixel| lut[pixel[channel] as usize]),
                                )?;
                                if row + 1 < height {
                                    start = start
                                        .checked_add(row_stride)
                                        .ok_or(Error::StorageOutOfBounds)?;
                                }
                            }
                        }
                        Ok(())
                    },
                )
            })?;
            return Ok(ImageSample::Decoded(crate::sample::image::DecodedSample {
                image,
                label: decoded.label,
            }));
        }

        let sample = ConvertImageDtypeConfig::new(DType::F32)
            .apply(ImageSample::Decoded(decoded), ImageAxisOrder::Hwc)?;
        let sample = LayoutConfig::new(ImageAxisOrder::Chw).apply(sample, ImageAxisOrder::Hwc)?;
        self.config.apply_trusted(sample, ImageAxisOrder::Chw)
    }

    fn apply_rgb_table(
        &self,
        sample: ImageSample,
        table: &[[f32; 256]; 3],
    ) -> RivetResult<ImageSample> {
        let ImageSample::Decoded(decoded) = &sample else {
            return self.config.apply_trusted(sample, self.input_layout);
        };
        let input = &decoded.image;
        let [_, _, 3] = input.dims() else {
            return self.config.apply_trusted(sample, self.input_layout);
        };
        let image = input.with_cpu_storage(|storage, layout| {
            let (rivet_core::CpuStorageRef::U8(values), Some((start, end))) =
                (storage, layout.contiguous_offsets())
            else {
                return Ok(None);
            };
            let values = values
                .get(start..end)
                .ok_or(rivet_core::Error::StorageOutOfBounds)?;
            let [reds, greens, blues] = table;
            rivet_core::Tensor::from_exact_writer::<f32, _, _>(
                input.dims(),
                input.device(),
                |output| {
                    for pixel in values.chunks_exact(3) {
                        output.write_next(reds[pixel[0] as usize])?;
                        output.write_next(greens[pixel[1] as usize])?;
                        output.write_next(blues[pixel[2] as usize])?;
                    }
                    Ok(())
                },
            )
            .map(Some)
        })?;
        if let Some(image) = image {
            Ok(ImageSample::Decoded(crate::sample::image::DecodedSample {
                image,
                label: decoded.label,
            }))
        } else {
            self.config.apply_trusted(sample, self.input_layout)
        }
    }

    // Keep the planar writer's view setup out of the common per-sample
    // dispatch body, which is also used by the RGB HWC fast path.
    #[inline(never)]
    fn apply_to_chw_sample(&self, sample: ImageSample) -> RivetResult<ImageSample> {
        let decoded = sample.into_decoded()?;
        // Rank changes are views; only the final CHW result is allocated.
        let image = self
            .config
            .apply_batch_to_chw_trusted(decoded.image.unsqueeze(0)?)?
            .squeeze(0)?;
        Ok(ImageSample::Decoded(crate::sample::image::DecodedSample {
            image,
            label: decoded.label,
        }))
    }
}

#[derive(Clone)]
pub(crate) enum SampleKernel {
    Semantic(ImageOp),
    SampleNormalize(CompiledNormalize),
    SampleNormalizeRgb(CompiledNormalize, std::sync::Arc<[[f32; 256]; 3]>),
    SampleNormalizeToChw(CompiledNormalize),
    ToTensorNormalize(CompiledNormalize, std::sync::Arc<[[f32; 256]; 3]>),
    RandomApply {
        probability: f64,
        key: OpKey,
        body: CompiledProgram,
    },
    RandomChoice {
        key: OpKey,
        branches: Vec<CompiledProgram>,
        cumulative_weights: Option<Vec<f64>>,
    },
    RandomOrder {
        key: OpKey,
        ops: Vec<CompiledSampleOp>,
    },
}

#[derive(Clone)]
pub(crate) enum BatchKernel {
    ToDtype {
        dtype: DType,
        scale: bool,
        input_layout: ImageAxisOrder,
    },
    Normalize(CompiledNormalize),
    NormalizeToChw(CompiledNormalize),
    ConvertImageDtype {
        config: ConvertImageDtypeConfig,
        input_layout: ImageAxisOrder,
    },
    Layout {
        config: LayoutConfig,
        input_layout: ImageAxisOrder,
    },
}

#[derive(Clone)]
pub(crate) struct CompiledSampleOp {
    pub(crate) kernel: SampleKernel,
    pub(crate) random_key: Option<OpKey>,
    pub(crate) input_state: PipelineImageState,
}

#[derive(Clone)]
pub(crate) struct CompiledProgram {
    pub(crate) ops: Vec<CompiledSampleOp>,
}

impl CompiledProgram {
    pub(crate) fn execute(
        &self,
        mut sample: ImageSample,
        ctx: &SampleContext,
    ) -> RivetResult<ImageSample> {
        for op in &self.ops {
            sample = op.execute(sample, ctx)?;
        }
        Ok(sample)
    }
}

#[allow(dead_code)]
impl CompiledSampleOp {
    pub(crate) fn output_multiplier(&self) -> usize {
        match &self.kernel {
            SampleKernel::Semantic(op) => op.output_multiplier(),
            _ => 1,
        }
    }

    pub(crate) fn expand(&self, sample: ImageSample) -> RivetResult<Vec<ImageSample>> {
        let layout = match self.input_state {
            PipelineImageState::Decoded { axis_order, .. } => axis_order,
            _ => return Err(invalid_pipeline("multi-view crop requires decoded input")),
        };
        match &self.kernel {
            SampleKernel::Semantic(ImageOp::FiveCrop(config)) => config.apply(sample, layout),
            SampleKernel::Semantic(ImageOp::TenCrop(config)) => config.apply(sample, layout),
            _ => Err(invalid_pipeline("operator is not a multi-view crop")),
        }
    }

    pub(crate) fn is_decode(&self) -> bool {
        matches!(self.kernel, SampleKernel::Semantic(ImageOp::Decode(_)))
    }

    pub(crate) fn execute(
        &self,
        mut sample: ImageSample,
        ctx: &SampleContext,
    ) -> RivetResult<ImageSample> {
        match &self.kernel {
            SampleKernel::Semantic(kernel) => {
                kernel.apply_sample_compiled(sample, ctx, self.input_state, self.random_key)
            }
            SampleKernel::SampleNormalize(kernel) => {
                kernel.config.apply_trusted(sample, kernel.input_layout)
            }
            SampleKernel::SampleNormalizeRgb(kernel, table) => {
                kernel.apply_rgb_table(sample, table)
            }
            SampleKernel::SampleNormalizeToChw(kernel) => kernel.apply_to_chw_sample(sample),
            SampleKernel::ToTensorNormalize(kernel, table) => {
                kernel.apply_to_tensor_normalize(sample, table)
            }
            SampleKernel::RandomApply {
                probability,
                key,
                body,
            } => {
                debug_assert!(
                    probability.is_finite() && (0.0..=1.0).contains(probability),
                    "RandomApply probability must be finite and in [0, 1]"
                );
                let mut rng = ctx.stream(*key);
                if rng.next_f64() < *probability {
                    body.execute(sample, ctx)
                } else {
                    Ok(sample)
                }
            }
            SampleKernel::RandomChoice {
                key,
                branches,
                cumulative_weights,
            } => {
                debug_assert!(!branches.is_empty(), "RandomChoice must have branches");
                let mut rng = ctx.stream(*key);
                let branch = super::choice::choose_branch(
                    &mut rng,
                    branches.len(),
                    cumulative_weights.as_deref(),
                )?;
                branches[branch].execute(sample, ctx)
            }
            SampleKernel::RandomOrder { key, ops } => {
                let mut order: Vec<usize> = (0..ops.len()).collect();
                let mut rng = ctx.stream(*key);
                for index in (1..order.len()).rev() {
                    let swap = rng.gen_range_usize(0..index + 1)?;
                    order.swap(index, swap);
                }
                for index in order {
                    sample = ops[index].execute(sample, ctx)?;
                }
                Ok(sample)
            }
        }
    }

    pub(crate) fn execution_kind(&self) -> super::image::ExecutionKind {
        super::image::ExecutionKind::Sample
    }

    pub(crate) fn name(&self) -> &'static str {
        match &self.kernel {
            SampleKernel::Semantic(op) => op.name(),
            SampleKernel::SampleNormalize(_) | SampleKernel::SampleNormalizeRgb(..) => {
                "NormalizeSample"
            }
            SampleKernel::SampleNormalizeToChw(_) => "NormalizeToChwSample",
            SampleKernel::ToTensorNormalize(..) => "ToTensorNormalizeSample",
            SampleKernel::RandomApply { .. } => "RandomApply",
            SampleKernel::RandomChoice { .. } => "RandomChoice",
            SampleKernel::RandomOrder { .. } => "RandomOrder",
        }
    }
}

#[allow(dead_code)]
impl BatchKernel {
    pub(crate) fn execution_kind(&self) -> super::image::ExecutionKind {
        super::image::ExecutionKind::Batch
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::ToDtype { .. } => "ToDtype",
            Self::Normalize(_) => "Normalize",
            Self::NormalizeToChw(_) => "NormalizeToChw",
            Self::ConvertImageDtype { .. } => "ConvertImageDtype",
            Self::Layout { .. } => "Layout",
        }
    }

    pub(crate) fn transition(&self, input: PipelineImageState) -> RivetResult<PipelineImageState> {
        match self {
            Self::ToDtype { dtype, scale, .. } => {
                ImageOp::V2(crate::transforms::V2Config::ToDtype {
                    dtype: *dtype,
                    scale: *scale,
                })
                .transition(input)
            }
            Self::Normalize(op) => ImageOp::Normalize(op.config.clone()).transition(input),
            Self::ConvertImageDtype { config, .. } => {
                ImageOp::ConvertImageDtype(config.clone()).transition(input)
            }
            Self::Layout { config, .. } => ImageOp::Layout(config.clone()).transition(input),
            Self::NormalizeToChw(_) => match input {
                PipelineImageState::Decoded {
                    dtype: DType::U8,
                    axis_order: ImageAxisOrder::Hwc,
                } => Ok(PipelineImageState::Decoded {
                    dtype: DType::F32,
                    axis_order: ImageAxisOrder::Chw,
                }),
                _ => Err(invalid_pipeline("NormalizeToChw requires U8 HWC input")),
            },
        }
    }

    pub(crate) fn execute(&self, batch: rivet_core::Tensor) -> RivetResult<rivet_core::Tensor> {
        match self {
            Self::ToDtype {
                dtype,
                scale,
                input_layout,
            } => crate::transforms::V2Config::ToDtype {
                dtype: *dtype,
                scale: *scale,
            }
            .apply_batch(batch, *input_layout),
            Self::Normalize(op) => op.config.apply_batch_trusted(batch, op.input_layout),
            Self::NormalizeToChw(op) => {
                debug_assert_eq!(op.input_layout, ImageAxisOrder::Hwc);
                op.config.apply_batch_to_chw_trusted(batch)
            }
            Self::ConvertImageDtype {
                config,
                input_layout,
            } => config.apply_batch_trusted(batch, *input_layout),
            Self::Layout {
                config,
                input_layout,
            } => config.apply_batch_trusted(batch, *input_layout),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::image::DecodedSample;
    use rivet_core::{Device, Tensor};

    #[test]
    fn to_tensor_normalize_preserves_rounding_on_strided_images() {
        for channels in [1, 3] {
            let pixels = Tensor::from_exact_iter(
                (0..3 * 258 * channels).map(|value| (value % 256) as u8),
                [3, 258, channels],
                &Device::Cpu,
            )
            .unwrap();
            let crop = pixels.narrow(0, 1, 2).unwrap().narrow(1, 1, 256).unwrap();
            let normalize = NormalizeConfig::new(vec![0.4914], vec![0.247]);
            for image in [crop.clone(), crop.permute(&[1, 0, 2]).unwrap()] {
                let sample = ImageSample::Decoded(DecodedSample { image, label: 7 });
                let converted = ConvertImageDtypeConfig::new(DType::F32)
                    .apply(sample.clone(), ImageAxisOrder::Hwc)
                    .unwrap();
                let planar = LayoutConfig::new(ImageAxisOrder::Chw)
                    .apply(converted, ImageAxisOrder::Hwc)
                    .unwrap();
                let expected = normalize
                    .apply_trusted(planar, ImageAxisOrder::Chw)
                    .unwrap()
                    .into_decoded()
                    .unwrap();
                let compiled = CompiledNormalize {
                    config: normalize.clone(),
                    input_layout: ImageAxisOrder::Hwc,
                };
                let SampleKernel::ToTensorNormalize(kernel, table) =
                    compiled.into_to_tensor_normalize()
                else {
                    unreachable!()
                };
                let actual = kernel
                    .apply_to_tensor_normalize(sample, &table)
                    .unwrap()
                    .into_decoded()
                    .unwrap();
                assert!(actual.image.is_contiguous());
                assert_eq!(actual.image.dims(), expected.image.dims());
                assert_eq!(actual.label, expected.label);
                assert_eq!(
                    actual
                        .image
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>(),
                    expected
                        .image
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>(),
                );
            }
        }
    }
}
