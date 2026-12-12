//! Chunked VJP evaluation. The cached pullback is shared by all lanes.
//! Only the current chunk's seed views remain live between applications.
use super::{
    AutogradError, AutogradErrorKind, MultiPullback, Output, Pullback, Target, higher_order, mode,
};
use crate::cpu_backend::buffer::AlignedBufferBuilder;
use crate::{DType, Device, Error, Result, Shape, Tensor, WithDType};

use crate::autograd::{
    self,
    graph::{NodeKind, VjpRule},
    ir::linear,
};
use autograd::engine::PlanCache;
type Plan = autograd::engine::plan::BackwardPlan<std::sync::Arc<autograd::graph::Node>>;

fn restriction(plan: &Plan) -> Option<String> {
    if autograd::debug::enabled() {
        return Some("active gradient instrumentation".into());
    }
    if let reason @ Some(_) = linear::batch_restriction(plan) {
        return reason;
    }
    for s in &plan.steps {
        let node = &s.node;
        if node.extras.get().is_some() {
            return Some(format!("{} has per-seed hooks", node.op_name()));
        }
        if let NodeKind::Op {
            rule: VjpRule::Linearized(trace),
            ..
        } = &node.kind
        {
            // Keep dedicated scaled kernels when a rounded coefficient times
            // a seed could lose accuracy relative to the scalar pullback.
            if matches!(
                trace.0,
                VjpRule::Unary(_)
                    | VjpRule::Activation(_)
                    | VjpRule::Shape(autograd::ShapeRule::Reduce(_))
                    | VjpRule::Arithmetic(
                        autograd::ArithmeticRule::Div { .. }
                            | autograd::ArithmeticRule::Power { .. }
                    )
            ) {
                return Some(format!(
                    "{} retains its per-seed numerical kernel",
                    node.op_name()
                ));
            }
        }
    }
    None
}

impl Pullback {
    pub fn batch_restriction(&self) -> Option<String> {
        restriction(self.plan.get(
            std::slice::from_ref(&self.output),
            autograd::Destination::Transform(&[self.target.id]),
        ))
    }

    /// Apply a batch of cotangents, with a new leading axis on both the
    /// output seed and the input gradient. `chunk_size` must be positive.
    ///
    /// ```
    /// use rivet_core::{Device, Tensor, autograd::vjp};
    /// let x = Tensor::from_slice(&[1f64, 2.], 2, &Device::Cpu)?;
    /// let (_, pb) = vjp(Tensor::square, &x)?;
    /// let seeds = Tensor::from_slice(&[1f64, 0., 0., 1.], [2, 2], &Device::Cpu)?;
    /// assert_eq!(pb.apply_batched(&seeds, 1)?.to_vec::<f64>()?, [2., 0., 0., 4.]);
    /// # Ok::<(), rivet_core::Error>(())
    /// ```
    pub fn apply_batched(&self, seeds: &Tensor, chunk_size: usize) -> Result<Tensor> {
        let mut gradients = evaluate(
            &self.plan,
            std::slice::from_ref(&self.output),
            std::slice::from_ref(&self.target),
            std::iter::once(seeds),
            chunk_size,
            |row| Ok([self.apply(&row[0])?]),
        )?;
        Ok(gradients.pop().expect("one gradient per target"))
    }
}

impl MultiPullback {
    pub fn batch_restriction(&self) -> Option<String> {
        restriction(
            self.plan
                .get(&self.outputs, autograd::Destination::Transform(&self.ids)),
        )
    }

    /// Apply one seed batch per output. All leading batch lengths must
    /// agree. Results follow the original input positions.
    pub fn apply_batched(&self, seeds: &[Tensor], chunk_size: usize) -> Result<Vec<Tensor>> {
        self.batched_refs(seeds.iter(), chunk_size)
    }

    pub(super) fn batched_refs<'a>(
        &self,
        seeds: impl ExactSizeIterator<Item = &'a Tensor> + Clone,
        chunk_size: usize,
    ) -> Result<Vec<Tensor>> {
        evaluate(
            &self.plan,
            &self.outputs,
            &self.targets,
            seeds,
            chunk_size,
            |row| self.apply(row),
        )
    }
}

fn mismatch(output: &Output, reason: String) -> Error {
    Error::Autograd(AutogradError {
        kind: AutogradErrorKind::SeedMismatch,
        op: "vjp_batched",
        dtype: output.dtype,
        reason: reason.into(),
    })
}

fn validate<'a>(
    outputs: &[Output],
    seeds: impl ExactSizeIterator<Item = &'a Tensor>,
) -> Result<usize> {
    if outputs.len() != seeds.len() {
        return Err(mismatch(
            &outputs[0],
            format!(
                "expected {} seed batches, got {}",
                outputs.len(),
                seeds.len()
            ),
        ));
    }
    let mut batch = None;
    for (index, (output, seed)) in outputs.iter().zip(seeds).enumerate() {
        let shape = seed.dims();
        if shape.len() != output.shape.rank() + 1
            || shape[1..] != *output.shape.dims()
            || seed.dtype() != output.dtype
            || !seed.device().same_device(&output.device)
        {
            return Err(mismatch(
                output,
                format!(
                    "output {index} expected a batch of {:?} {} on {:?}, got {:?} {} on {:?}",
                    output.shape.dims(),
                    output.dtype.name(),
                    output.device,
                    shape,
                    seed.dtype().name(),
                    seed.device()
                ),
            ));
        }
        if let Some(n) = batch
            && n != shape[0]
        {
            return Err(mismatch(
                output,
                format!("output {index} expected {n} seeds, got {}", shape[0]),
            ));
        }
        if seed.history().is_some_and(|node| {
            !node.layer.id.is_eager() && !crate::autograd::mode::active().contains(&node.layer)
        }) {
            return Err(higher_order("vjp_batched", seed.dtype()));
        }
        batch = Some(shape[0]);
    }
    Ok(batch.expect("pullbacks have at least one output"))
}

fn evaluate<'a, R: IntoIterator<Item = Tensor>>(
    cache: &PlanCache,
    outputs: &[Output],
    targets: &[Target],
    seeds: impl ExactSizeIterator<Item = &'a Tensor> + Clone,
    chunk_size: usize,
    apply: impl Fn(&[Tensor]) -> Result<R>,
) -> Result<Vec<Tensor>> {
    if chunk_size == 0 {
        return Err(Error::InvalidArgument {
            op: "vjp_batched",
            reason: "chunk_size must be positive",
        });
    }
    if outputs.is_empty() {
        return Err(Error::InvalidArgument {
            op: "vjp_batched",
            reason: "cannot infer batch length from an empty seed tree",
        });
    }
    let batch = validate(outputs, seeds.clone())?;
    let parent = crate::autograd::pullback_scope(outputs[0].parent, seeds.clone());
    // Even a batch with no lanes cannot reuse an escaped pullback.
    drop(mode::reverse("vjp_batched", outputs[0].dtype, parent)?);
    let _recording = mode::GradModeGuard::new(!parent.is_eager());
    if batch > 1 && chunk_size > 1 {
        let ids = targets.iter().map(|t| t.id).collect::<Vec<_>>();
        let plan = cache.get(outputs, autograd::Destination::Transform(&ids));
        if restriction(plan).is_none() {
            let inputs = targets.iter().map(|t| (t.id, t.spec())).collect::<Vec<_>>();
            let results = outputs.iter().map(Output::spec).collect::<Vec<_>>();
            let map = linear::freeze_tape(plan, &inputs, &results)?.transpose()?;
            let args = seeds.cloned().collect::<Vec<_>>();
            return map
                .apply_batched(&args, chunk_size)?
                .into_iter()
                .map(|v| v.contiguous())
                .collect();
        }
    }
    let mut buffers = targets
        .iter()
        .map(|target| Batch::new(&target.shape, target.dtype, batch, !parent.is_eager()))
        .collect::<Result<Vec<_>>>()?;
    let capacity = batch
        .min(chunk_size)
        .checked_mul(outputs.len())
        .ok_or(Error::ShapeElementCountOverflow)?;
    let mut tile = Vec::new();
    tile.try_reserve_exact(capacity)
        .map_err(|_| Error::AllocationFailed {
            bytes: capacity.saturating_mul(size_of::<Tensor>()),
            alignment: align_of::<Tensor>(),
        })?;
    for begin in (0..batch).step_by(chunk_size) {
        let end = begin.saturating_add(chunk_size).min(batch);
        for i in begin..end {
            for seed in seeds.clone() {
                tile.push(seed.get(i)?);
            }
        }
        for row in tile.chunks_exact(outputs.len()) {
            for (buffer, gradient) in buffers.iter_mut().zip(apply(row)?) {
                buffer.append(gradient)?;
            }
        }
        tile.clear();
        for buffer in &mut buffers {
            buffer.flush()?;
        }
    }
    buffers
        .into_iter()
        .zip(targets)
        .map(|(buffer, target)| buffer.finish(&target.shape, &target.device, batch))
        .collect()
}

// The ordinary path copies each completed lane directly into its final
// aligned allocation. Nested calls use differentiable stack and concatenate
// operations instead of losing dependencies on outer inputs and seeds.
pub(in crate::autograd) enum Batch {
    F32(AlignedBufferBuilder<f32>),
    F64(AlignedBufferBuilder<f64>),
    Nested {
        rows: Vec<Tensor>,
        chunks: Vec<Tensor>,
    },
}

fn append<T: WithDType>(out: &mut AlignedBufferBuilder<T>, row: &Tensor) -> Result<()> {
    row.with_cpu_storage_inner(|storage, layout| {
        let data = T::cpu_storage_ref_as_slice(storage)?;
        if let Some((start, end)) = layout.contiguous_offsets() {
            out.extend_from_slice(&data[start..end])
        } else {
            out.extend_exact(layout.strided_index().map(|i| data[i]))
        }
    })
}

impl Batch {
    pub(in crate::autograd) fn new(
        shape: &Shape,
        dtype: DType,
        batch: usize,
        nested: bool,
    ) -> Result<Self> {
        let size = shape
            .checked_elem_count()?
            .checked_mul(batch)
            .ok_or(Error::ShapeElementCountOverflow)?;
        if nested && batch != 0 {
            return Ok(Self::Nested {
                rows: Vec::new(),
                chunks: Vec::new(),
            });
        }
        match dtype {
            DType::F32 => Ok(Self::F32(AlignedBufferBuilder::new(size)?)),
            DType::F64 => Ok(Self::F64(AlignedBufferBuilder::new(size)?)),
            dtype => Err(Error::UnsupportedDTypeForOp {
                op: "vjp_batched",
                dtype,
            }),
        }
    }
    pub(in crate::autograd) fn append(&mut self, gradient: Tensor) -> Result<()> {
        match self {
            Self::F32(out) => append(out, &gradient),
            Self::F64(out) => append(out, &gradient),
            Self::Nested { rows, .. } => {
                rows.push(gradient);
                Ok(())
            }
        }
    }
    pub(in crate::autograd) fn append_chunk(&mut self, tile: Tensor) -> Result<()> {
        match self {
            Self::F32(out) => append(out, &tile),
            Self::F64(out) => append(out, &tile),
            Self::Nested { chunks, .. } => {
                chunks.push(tile);
                Ok(())
            }
        }
    }
    pub(in crate::autograd) fn flush(&mut self) -> Result<()> {
        if let Self::Nested { rows, chunks } = self {
            chunks.push(Tensor::stack(&rows.iter().collect::<Vec<_>>(), 0)?);
            rows.clear();
        }
        Ok(())
    }
    pub(in crate::autograd) fn finish(
        self,
        row: &Shape,
        device: &Device,
        batch: usize,
    ) -> Result<Tensor> {
        let mut dims = Vec::with_capacity(row.rank() + 1);
        dims.push(batch);
        dims.extend_from_slice(row.dims());
        let shape = Shape::from(dims);
        match self {
            Self::F32(out) => Tensor::from_aligned_buffer(out.finish()?, shape, device),
            Self::F64(out) => Tensor::from_aligned_buffer(out.finish()?, shape, device),
            Self::Nested { mut chunks, .. } if chunks.len() == 1 => {
                Ok(chunks.pop().expect("one chunk"))
            }
            Self::Nested { chunks, .. } => Tensor::cat(&chunks.iter().collect::<Vec<_>>(), 0),
        }
    }
}
