//! Executable vision nodes. Both the fused CPU path and the DAG executor use
//! these same statically typed kernels; no compatibility execution plan exists.
use crate::errors::{RivetResult, invalid_pipeline};
use crate::pipeline::graph::ValueGranularity;
use crate::pipeline::op::{
    BatchConfig, BatchKernel, CompiledSampleOp, PipelineImageState, SampleContext, SourceOp,
};
use crate::sample::image::{DecodedSample, ImageAxisOrder, ImageBatch, ImageSample};
use rivet_core::Tensor;
use rivet_data::random::{OpKey, RandomContext, SampleKey};
use rivet_exec::physical::{
    ExecutableGraph, ExecutionValue, Morsel, PhysicalOperator, PhysicalProfiler,
};
use rivet_exec::runtime::{RuntimeError, RuntimeResult};
use std::sync::Arc;

/// Compile-time diagnostics only. Executable kernels live on physical nodes.
#[derive(Clone)]
pub struct ImageGraphInfo {
    pub input_state: PipelineImageState,
    /// Number of flattened output views per source sample (one without crops).
    pub views_per_sample: usize,
    /// State entering the first physical batch barrier (also for DAGs).
    pub pre_batch_state: PipelineImageState,
    pub output_state: PipelineImageState,
    pub(crate) sample_count: usize,
    pub(crate) batch_count: usize,
    pub(crate) first_sample: Option<&'static str>,
    pub(crate) first_batch: Option<&'static str>,
    pub(crate) batch_native: bool,
    #[cfg(test)]
    pub(crate) sample_ops: Vec<CompiledSampleOp>,
    #[cfg(test)]
    pub(crate) batch_ops: Vec<BatchKernel>,
}
impl ImageGraphInfo {
    pub fn sample_op_count(&self) -> usize {
        self.sample_count
    }
    pub fn batch_op_count(&self) -> usize {
        self.batch_count
    }
    pub fn first_sample_op_name(&self) -> Option<&'static str> {
        self.first_sample
    }
    pub fn first_batch_op_name(&self) -> Option<&'static str> {
        self.first_batch
    }
    pub fn can_use_batch_native(&self) -> bool {
        self.batch_native
    }
}

/// Typed operator payloads are shared by physical nodes and the linear
/// executor's cached traversal. The fast path avoids erased operator calls and
/// an extra enum/program wrapper for each sample transform.
pub(crate) struct SampleNode {
    pub(crate) op: CompiledSampleOp,
    pub(crate) random: RandomContext,
}
impl SampleNode {
    #[inline]
    pub(crate) fn execute(&self, sample: ImageSample, index: usize) -> RivetResult<ImageSample> {
        self.op
            .execute(sample, &SampleContext::with_random(index, self.random))
    }
    fn execute_with_key(
        &self,
        sample: ImageSample,
        sample_key: SampleKey,
    ) -> RivetResult<ImageSample> {
        self.op.execute(
            sample,
            &SampleContext {
                sample_key,
                random: self.random,
            },
        )
    }
}
pub(crate) struct BatchNode {
    pub(crate) op: BatchKernel,
    pub(crate) output_layout: ImageAxisOrder,
}
impl BatchNode {
    #[inline]
    pub(crate) fn execute(&self, mut batch: ImageBatch) -> RivetResult<ImageBatch> {
        batch.images = self.op.execute(batch.images)?;
        batch.axis_order = self.output_layout;
        Ok(batch)
    }
}

pub(crate) enum ImageKernel {
    Source(SourceOp),
    Sample(Arc<SampleNode>),
    Batch { axis_order: ImageAxisOrder },
    BatchOp(Arc<BatchNode>),
    Concat { axis: usize },
    Identity,
}

/// View identities travel with the samples, separately from real source indices.
/// Ordinary single-view DAG envelopes do not allocate a key vector.
#[derive(Clone)]
struct ImageSamples {
    values: Vec<ImageSample>,
    keys: Option<Vec<SampleKey>>,
    decoded_bytes: Option<usize>,
}
impl From<Vec<ImageSample>> for ImageSamples {
    fn from(values: Vec<ImageSample>) -> Self {
        Self {
            values,
            keys: None,
            decoded_bytes: None,
        }
    }
}
impl std::ops::Deref for ImageSamples {
    type Target = [ImageSample];
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

#[derive(Clone)]
enum ImageValues {
    Samples(ImageSamples),
    Batch(ImageBatch),
}

fn runtime_error(error: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::Message(error.to_string())
}
fn take_values(morsel: &mut Morsel) -> RuntimeResult<ImageValues> {
    if morsel.values.len() != 1 {
        return Err(runtime_error("vision node requires one image envelope"));
    }
    let value = match morsel.values.pop().expect("checked envelope") {
        ExecutionValue::Encoded(value) | ExecutionValue::DecodedWithTensors(value, _) => value,
        _ => return Err(runtime_error("invalid vision envelope")),
    };
    let value = value
        .downcast::<ImageValues>()
        .map_err(|_| runtime_error("invalid vision value type"))?;
    Ok(Arc::try_unwrap(value).unwrap_or_else(|shared| (*shared).clone()))
}
fn decoded_rgb_bytes(
    samples: &[ImageSample],
    inspections: &mut usize,
) -> RuntimeResult<(usize, bool)> {
    let overflow = || runtime_error("managed image output size overflow");
    samples
        .iter()
        .try_fold((0usize, true), |(total, all_jpeg), sample| {
            let ImageSample::Encoded(sample) = sample else {
                return Err(runtime_error("managed Decode requires encoded input"));
            };
            *inspections += 1;
            let reader = image::ImageReader::new(std::io::Cursor::new(sample.image.as_slice()))
                .with_guessed_format()
                .map_err(runtime_error)?;
            let jpeg = reader.format() == Some(image::ImageFormat::Jpeg);
            let (width, height) = reader.into_dimensions().map_err(runtime_error)?;
            let bytes = (width as usize)
                .checked_mul(height as usize)
                .and_then(|pixels| pixels.checked_mul(3))
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(overflow)?;
            Ok((bytes, all_jpeg && jpeg))
        })
}

fn put_values(morsel: &mut Morsel, values: ImageValues) {
    match &values {
        ImageValues::Samples(samples) => {
            morsel.bytes = samples
                .iter()
                .map(|sample| match sample {
                    ImageSample::Encoded(s) => s.image.len(),
                    ImageSample::Decoded(s) => s.image.logical_bytes(),
                })
                .sum();
            if let Some(keys) = &samples.keys {
                morsel.bytes = morsel
                    .bytes
                    .saturating_add(keys.len().saturating_mul(std::mem::size_of::<SampleKey>()));
            }
            morsel.granularity = ValueGranularity::Sample;
            morsel.shape = None;
            morsel.dtype = None;
        }
        ImageValues::Batch(batch) => {
            morsel.bytes = batch
                .images
                .logical_bytes()
                .saturating_add(batch.labels.logical_bytes());
            morsel.shape = Some(batch.images.dims().to_vec());
            morsel.dtype = Some(batch.images.dtype());
            morsel.granularity = ValueGranularity::Batch;
        }
    }
    morsel.residency = rivet_exec::physical::MorselResidency::Host;
    let encoded = matches!(&values, ImageValues::Samples(samples) if matches!(samples.first(), Some(ImageSample::Encoded(_))));
    let value = Arc::new(values);
    morsel.values = vec![if encoded {
        ExecutionValue::Encoded(value)
    } else {
        ExecutionValue::DecodedWithTensors(value, visit_image_tensors)
    }];
}
fn visit_image_tensors(envelope: &dyn std::any::Any, visit: &mut dyn FnMut(&Tensor)) {
    match envelope.downcast_ref::<ImageValues>() {
        Some(ImageValues::Samples(samples)) => {
            for sample in samples.iter() {
                if let ImageSample::Decoded(sample) = sample {
                    visit(&sample.image);
                }
            }
        }
        Some(ImageValues::Batch(batch)) => {
            visit(&batch.images);
            visit(&batch.labels);
        }
        None => {}
    }
}

fn stack_morsel(
    mut morsel: Morsel,
    axis_order: ImageAxisOrder,
    mut workspace: Option<&mut Vec<i64>>,
) -> RuntimeResult<Morsel> {
    let values = take_values(&mut morsel)?;
    let values = if let ImageValues::Samples(samples) = values {
        let capacity = samples.len();
        let mut builder = if let Some(labels) = &mut workspace {
            crate::batch::ImageBatchBuilder::with_reusable_labels(capacity, std::mem::take(*labels))
        } else {
            crate::batch::ImageBatchBuilder::with_capacity(capacity)
        };
        for sample in samples.values {
            builder
                .push(sample.into_decoded().map_err(runtime_error)?)
                .map_err(runtime_error)?;
        }
        let mut batch = match workspace {
            Some(labels) => builder.finish_reusing_labels(labels),
            None => builder.finish(),
        }
        .map_err(runtime_error)?;
        batch.axis_order = axis_order;
        ImageValues::Batch(batch)
    } else {
        values
    };
    put_values(&mut morsel, values);
    Ok(morsel)
}

impl PhysicalOperator for ImageKernel {
    fn name(&self) -> &str {
        match self {
            Self::Source(_) => "ImageRead",
            Self::Sample(node) => node.op.name(),
            Self::Batch { .. } => "ImageStack",
            Self::BatchOp(node) => node.op.name(),
            Self::Concat { .. } => "ImageConcat",
            Self::Identity => "ImageIdentity",
        }
    }
    fn supports_direct_unary(&self) -> bool {
        !matches!(self, Self::Concat { .. })
    }
    fn workspace_type(&self) -> Option<std::any::TypeId> {
        matches!(self, Self::Batch { .. }).then(std::any::TypeId::of::<Vec<i64>>)
    }

    fn new_workspace(&self) -> Box<dyn std::any::Any + Send + Sync> {
        Box::new(Vec::<i64>::new())
    }

    fn execute_in_workspace(
        &self,
        input: Morsel,
        workspace: &mut (dyn std::any::Any + Send + Sync),
    ) -> RuntimeResult<Morsel> {
        let Self::Batch { axis_order } = self else {
            return self.execute(input);
        };
        let labels = workspace
            .downcast_mut::<Vec<i64>>()
            .ok_or_else(|| runtime_error("image stack workspace has the wrong type"))?;
        stack_morsel(input, *axis_order, Some(labels))
    }

    fn managed_output_bytes(&self, inputs: &[Morsel]) -> RuntimeResult<Option<usize>> {
        let decode = matches!(self, Self::Sample(node) if node.op.is_decode());
        if !decode && !matches!(self, Self::Batch { .. }) {
            return Ok(None);
        }

        let [input] = inputs else {
            return Err(runtime_error("managed image kernel requires one input"));
        };
        let [ExecutionValue::Encoded(value) | ExecutionValue::DecodedWithTensors(value, _)] =
            input.values.as_slice()
        else {
            return Err(runtime_error(
                "managed image kernel requires one image envelope",
            ));
        };
        let values = value
            .downcast_ref::<ImageValues>()
            .ok_or_else(|| runtime_error("invalid managed image envelope"))?;
        let ImageValues::Samples(samples) = values else {
            return Ok(None);
        };
        if decode {
            return match samples.decoded_bytes {
                Some(bytes) => Ok(Some(bytes)),
                None => decoded_rgb_bytes(samples, &mut 0).map(|(bytes, _)| Some(bytes)),
            };
        }
        let overflow = || runtime_error("managed image output size overflow");
        let bytes = samples.iter().try_fold(0usize, |total, sample| {
            let ImageSample::Decoded(sample) = sample else {
                return Err(runtime_error("managed ImageStack requires decoded input"));
            };
            total
                .checked_add(sample.image.logical_bytes())
                .and_then(|bytes| bytes.checked_add(std::mem::size_of::<i64>()))
                .ok_or_else(overflow)
        })?;
        Ok(Some(bytes))
    }

    fn execute(&self, mut morsel: Morsel) -> RuntimeResult<Morsel> {
        let values = match self {
            Self::Source(source) => {
                if !morsel.values.is_empty() {
                    return Ok(morsel);
                }
                let samples = source
                    .get_many(&morsel.source_indices)
                    .map_err(runtime_error)?;
                if samples.len() != morsel.source_indices.len() {
                    return Err(runtime_error(
                        "source sample count does not match requested indices",
                    ));
                }
                ImageValues::Samples(samples.into())
            }
            Self::Identity => return Ok(morsel),
            Self::Sample(node) => {
                let ImageValues::Samples(samples) = take_values(&mut morsel)? else {
                    return Err(runtime_error("sample kernel received a batch"));
                };
                if samples.len() != morsel.source_indices.len() {
                    return Err(runtime_error("sample count does not match source indices"));
                }
                let multiplier = node.op.output_multiplier();
                if multiplier == 1 {
                    let mut output = Vec::with_capacity(samples.len());
                    for (position, sample) in samples.values.into_iter().enumerate() {
                        let key = samples.keys.as_ref().map_or_else(
                            || SampleKey::from_index(morsel.source_indices[position]),
                            |keys| keys[position],
                        );
                        output.push(node.execute_with_key(sample, key).map_err(runtime_error)?);
                    }
                    ImageValues::Samples(ImageSamples {
                        values: output,
                        keys: samples.keys,
                        decoded_bytes: None,
                    })
                } else {
                    let count = samples
                        .len()
                        .checked_mul(multiplier)
                        .ok_or_else(|| runtime_error("multi-view sample count overflow"))?;
                    let mut output = Vec::with_capacity(count);
                    let mut indices = Vec::with_capacity(count);
                    let mut keys = Vec::with_capacity(count);
                    for (position, sample) in samples.values.into_iter().enumerate() {
                        let index = morsel.source_indices[position];
                        let parent = samples
                            .keys
                            .as_ref()
                            .map_or_else(|| SampleKey::from_index(index), |keys| keys[position]);
                        for (view, sample) in node
                            .op
                            .expand(sample)
                            .map_err(runtime_error)?
                            .into_iter()
                            .enumerate()
                        {
                            output.push(sample);
                            indices.push(index);
                            keys.push(SampleKey::from_u64(
                                OpKey::from_u64(parent.as_u64())
                                    .derive(OpKey::from_parts(node.op.name(), view as u32))
                                    .as_u64(),
                            ));
                        }
                    }
                    morsel.source_indices = indices;
                    ImageValues::Samples(ImageSamples {
                        values: output,
                        keys: Some(keys),
                        decoded_bytes: None,
                    })
                }
            }
            Self::Batch { axis_order } => {
                return stack_morsel(morsel, *axis_order, None);
            }
            Self::BatchOp(node) => {
                match take_values(&mut morsel)? {
                    ImageValues::Batch(batch) => {
                        ImageValues::Batch(node.execute(batch).map_err(runtime_error)?)
                    }
                    ImageValues::Samples(samples) => {
                        // A DAG may share this value before its explicit batch
                        // barrier. Preserve sample granularity on that edge.
                        let mut output = Vec::with_capacity(samples.len());
                        for sample in samples.values {
                            let mut sample = sample.into_decoded().map_err(runtime_error)?;
                            let mut images = sample.image.unsqueeze(0).map_err(runtime_error)?;
                            images = node.op.execute(images).map_err(runtime_error)?;
                            sample.image = images.squeeze(0).map_err(runtime_error)?;
                            output.push(ImageSample::Decoded(sample));
                        }
                        ImageValues::Samples(ImageSamples {
                            values: output,
                            keys: samples.keys,
                            decoded_bytes: None,
                        })
                    }
                }
            }
            Self::Concat { .. } => {
                return Err(runtime_error("ImageConcat requires multiple inputs"));
            }
        };
        put_values(&mut morsel, values);
        Ok(morsel)
    }
    fn execute_inputs(&self, mut inputs: Vec<Morsel>) -> RuntimeResult<Morsel> {
        let Self::Concat { axis } = self else {
            if inputs.len() != 1 {
                return Err(runtime_error("unary vision node received multiple inputs"));
            }
            return self.execute(inputs.pop().expect("checked input"));
        };
        if inputs.len() < 2 {
            return Err(runtime_error("ImageConcat requires at least two inputs"));
        }
        let mut first = inputs.remove(0);
        if inputs.iter().any(|input| {
            input.sequence_id != first.sequence_id
                || input.source_indices != first.source_indices
                || input.granularity != first.granularity
                || input.residency != first.residency
        }) {
            return Err(runtime_error(
                "ImageConcat inputs refer to different samples or residency",
            ));
        }
        let mut values = vec![take_values(&mut first)?];
        for mut input in inputs {
            values.push(take_values(&mut input)?);
        }
        let merged = match &values[0] {
            ImageValues::Samples(samples) => {
                let mut output = Vec::with_capacity(samples.len());
                for position in 0..samples.len() {
                    let branches = values
                        .iter()
                        .map(|value| match value {
                            ImageValues::Samples(samples) => samples
                                .get(position)
                                .cloned()
                                .ok_or_else(|| {
                                    invalid_pipeline("ImageConcat sample count mismatch")
                                })?
                                .into_decoded(),
                            _ => Err(invalid_pipeline("ImageConcat granularity mismatch")),
                        })
                        .collect::<RivetResult<Vec<_>>>()
                        .map_err(runtime_error)?;
                    if branches
                        .iter()
                        .any(|sample| sample.label != branches[0].label)
                    {
                        return Err(runtime_error("ImageConcat labels must match"));
                    }
                    let tensors = branches
                        .iter()
                        .map(|sample| &sample.image)
                        .collect::<Vec<_>>();
                    output.push(ImageSample::Decoded(DecodedSample {
                        image: Tensor::cat(&tensors, *axis).map_err(runtime_error)?,
                        label: branches[0].label,
                    }));
                }
                ImageValues::Samples(ImageSamples {
                    values: output,
                    keys: samples.keys.clone(),
                    decoded_bytes: None,
                })
            }
            ImageValues::Batch(first_batch) => {
                let labels = first_batch.labels.to_vec::<i64>().map_err(runtime_error)?;
                let batches = values
                    .iter()
                    .map(|value| match value {
                        ImageValues::Batch(batch) => Ok(batch),
                        _ => Err(runtime_error("ImageConcat granularity mismatch")),
                    })
                    .collect::<RuntimeResult<Vec<_>>>()?;
                if batches
                    .iter()
                    .any(|batch| batch.axis_order != first_batch.axis_order)
                {
                    return Err(runtime_error("ImageConcat layouts must match"));
                }
                for batch in &batches[1..] {
                    if batch.labels.to_vec::<i64>().map_err(runtime_error)? != labels {
                        return Err(runtime_error("ImageConcat labels must match"));
                    }
                }
                ImageValues::Batch(ImageBatch {
                    images: Tensor::cat(
                        &batches
                            .iter()
                            .map(|batch| &batch.images)
                            .collect::<Vec<_>>(),
                        axis + 1,
                    )
                    .map_err(runtime_error)?,
                    labels: first_batch.labels.clone(),
                    axis_order: first_batch.axis_order,
                })
            }
        };
        put_values(&mut first, merged);
        Ok(first)
    }
}

/// Sum unique managed allocations in the physical DAG. Aliases and edges
/// carry no allocation charge. The execution-time backing check handles
/// reuse and lifetimes when this conservative sum exceeds the budget.
#[derive(Clone, Copy, Default)]
pub(crate) struct ManagedImagePreflight {
    pub(crate) decodes: usize,
    pub(crate) fixed_bytes_per_source: Option<usize>,
    pub(crate) rgb_stack_copies: usize,
}

impl ManagedImagePreflight {
    pub(crate) fn prepare(
        &self,
        source: &SourceOp,
        morsel: &mut Morsel,
        max_encoded_bytes: usize,
        profiler: &PhysicalProfiler,
    ) -> RuntimeResult<Option<usize>> {
        let started = profiler.is_enabled().then(std::time::Instant::now);
        let samples = source.get_many(&morsel.source_indices);
        if let Some(started) = started {
            profiler.record_dag_preflight_read(started.elapsed());
        }
        let samples = samples.map_err(runtime_error)?;
        if samples.len() != morsel.source_indices.len() {
            return Err(runtime_error(
                "source sample count does not match requested indices",
            ));
        }
        let encoded_bytes = samples.iter().try_fold(0usize, |total, sample| {
            let ImageSample::Encoded(sample) = sample else {
                return Err(runtime_error("image preflight requires encoded input"));
            };
            total
                .checked_add(sample.image.len())
                .ok_or_else(|| runtime_error("pending encoded byte count overflow"))
        })?;
        if encoded_bytes > max_encoded_bytes {
            // The coordinator reports the capacity error. Do not retain or
            // inspect the oversized batch.
            morsel.bytes = encoded_bytes;
            return Ok(None);
        }
        let mut samples = ImageSamples::from(samples);
        let mut inspections = 0;
        let decoded = decoded_rgb_bytes(&samples, &mut inspections);
        if profiler.is_enabled() {
            profiler.record_dag_preflight_dimension_checks(inspections);
        }
        let (rgb, all_jpeg) = decoded?;
        let bound = (|| {
            if !all_jpeg {
                return None;
            }
            let copies = self.decodes.checked_add(self.rgb_stack_copies)?;
            rgb.checked_mul(copies)?
                .checked_add(self.fixed_bytes_per_source?.checked_mul(samples.len())?)
        })();
        samples.decoded_bytes = Some(rgb);
        put_values(morsel, ImageValues::Samples(samples));
        Ok(bound)
    }
}

pub(crate) struct ImageExecutionGraph {
    pub(crate) executable: Arc<ExecutableGraph>,
    pub(crate) info: ImageGraphInfo,
    pub(crate) source: SourceOp,
    pub(crate) batch: BatchConfig,
    pub(crate) sample_nodes: Vec<Arc<SampleNode>>,
    pub(crate) batch_nodes: Vec<Arc<BatchNode>>,
    pub(crate) linear: bool,
    pub(crate) managed_bytes_per_morsel: Option<usize>,
    pub(crate) managed_preflight: Option<ManagedImagePreflight>,
    pub(crate) explanation: String,
}
impl ImageExecutionGraph {
    pub(crate) fn apply_sample_ops(
        &self,
        mut sample: ImageSample,
        index: usize,
    ) -> RivetResult<DecodedSample> {
        for node in &self.sample_nodes {
            sample = node.execute(sample, index)?;
        }
        sample.into_decoded()
    }
    pub(crate) fn decode_sample(
        &self,
        mut sample: ImageSample,
        index: usize,
    ) -> RivetResult<ImageSample> {
        for node in &self.sample_nodes {
            if node.op.is_decode() {
                sample = node.execute(sample, index)?;
            }
        }
        Ok(sample)
    }
    pub(crate) fn apply_sample_transforms(
        &self,
        mut sample: ImageSample,
        index: usize,
    ) -> RivetResult<DecodedSample> {
        for node in &self.sample_nodes {
            if !node.op.is_decode() {
                sample = node.execute(sample, index)?;
            }
        }
        sample.into_decoded()
    }
    pub(crate) fn apply_batch_ops(&self, mut batch: ImageBatch) -> RivetResult<ImageBatch> {
        for node in &self.batch_nodes {
            batch = node.execute(batch)?;
        }
        Ok(batch)
    }
    pub(crate) fn output_batch(mut morsel: Morsel) -> RivetResult<ImageBatch> {
        match take_values(&mut morsel).map_err(|error| invalid_pipeline(error.to_string()))? {
            ImageValues::Batch(batch) => Ok(batch),
            _ => Err(invalid_pipeline("image graph sink must produce a batch")),
        }
    }
}
