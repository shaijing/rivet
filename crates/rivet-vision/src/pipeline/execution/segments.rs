//! Batch placement for the linear executor. The input kernels are in the
//! physical order established by inference, including normalization groups.
use std::sync::Arc;

use rivet_core::Device;
use rivet_data::random::{OpKey, RandomContext};

use crate::batch::ImageBatchBuilder;
use crate::errors::VisionResult;
use crate::pipeline::execution::physical::{BatchNode, SampleNode};
use crate::pipeline::fusion::Fusion;
use crate::pipeline::op::ImageOp;
use crate::sample::image::{DecodedSample, ImageAxisOrder, ImageBatch, ImageSample};

pub(super) struct Candidate {
    pub ops: Vec<(ImageOp, Option<OpKey>)>,
    pub input: ImageAxisOrder,
    pub output: ImageAxisOrder,
    pub stackable: bool,
}

enum Segment {
    Tensor(Fusion),
    Samples(Vec<Arc<SampleNode>>, ImageAxisOrder),
    Batch(Arc<BatchNode>),
}

pub(crate) struct Segments {
    pub(crate) input: ImageAxisOrder,
    stages: Vec<Segment>,
    random: RandomContext,
    pub(crate) count: usize,
}

impl Segments {
    pub(crate) fn is_single_fusion(&self) -> bool {
        matches!(self.stages.as_slice(), [Segment::Tensor(_)])
    }

    pub(super) fn plan(
        candidates: &[Candidate],
        samples: &mut Vec<Arc<SampleNode>>,
        batches: &mut Vec<Arc<BatchNode>>,
        random: RandomContext,
    ) -> Option<Self> {
        // Leave the worker prefix on the parallel sample path. A crop that
        // makes heterogeneous inputs uniform must run before the first stack.
        let mut first = None;
        let mut stages = vec![];
        let mut count = 0;
        let mut i = 0;
        while i < candidates.len() {
            let candidate = &candidates[i];
            if candidate.stackable {
                let mut ops = vec![];
                let mut end = i;
                for next in &candidates[i..] {
                    if next.ops.is_empty() || !next.ops.iter().all(|(op, _)| Fusion::supports(op)) {
                        break;
                    }
                    ops.extend_from_slice(&next.ops);
                    end += 1;
                }
                // Layout alone is a strided view. Compiling it would turn
                // zero-copy exports into freshly packed allocations.
                if ops.iter().any(|(op, _)| !matches!(op, ImageOp::Layout(_)))
                    && let Some(region) = Fusion::new(&ops, candidate.input)
                {
                    first.get_or_insert(i);
                    stages.push(Segment::Tensor(region));
                    count += 1;
                    i = end;
                    continue;
                }
            }
            if first.is_some() {
                if let Some(node) = samples.get(i) {
                    if let Some(Segment::Samples(nodes, order)) = stages.last_mut() {
                        nodes.push(node.clone());
                        *order = candidate.output;
                    } else {
                        stages.push(Segment::Samples(vec![node.clone()], candidate.output));
                    }
                } else {
                    stages.push(Segment::Batch(batches[i - samples.len()].clone()));
                }
            }
            i += 1;
        }
        let first = first?;
        batches.truncate(first.saturating_sub(samples.len()));
        samples.truncate(first);
        Some(Self {
            input: candidates[first].input,
            stages,
            random,
            count,
        })
    }

    pub(crate) fn run(
        &self,
        mut batch: ImageBatch,
        indices: &[usize],
        device: &Device,
    ) -> VisionResult<ImageBatch> {
        for stage in &self.stages {
            batch = match stage {
                Segment::Tensor(region) => region.run(batch, indices, self.random, device)?,
                Segment::Batch(node) => node.execute(batch.to_device(&Device::Cpu)?)?,
                Segment::Samples(nodes, order) => {
                    let batch = batch.to_device(&Device::Cpu)?;
                    let labels = batch.labels.to_vec1::<i64>()?;
                    let mut builder = ImageBatchBuilder::with_capacity(indices.len());
                    for (row, &index) in indices.iter().enumerate() {
                        let mut sample = ImageSample::Decoded(DecodedSample {
                            image: batch.images.get(row)?,
                            label: labels[row],
                        });
                        for node in nodes {
                            sample = node.execute(sample, index)?;
                        }
                        builder.push(sample.into_decoded()?)?;
                    }
                    let mut out = builder.finish()?;
                    out.axis_order = *order;
                    out
                }
            };
        }
        Ok(batch)
    }
}
