//! Morsel execution and scheduling for stages bound by data pipelines.

use std::any::{Any, TypeId};
use std::fmt;
use std::mem::DropGuard;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rivet_core::{DType, Tensor};

use crate::pipeline::graph::{DeviceClass, NodeId, ValueGranularity};
use crate::runtime::memory::KernelMemoryRequirements;
use crate::runtime::{RuntimeError, RuntimeResult};

/// Dense identifier local to a single execution or pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StageId(pub usize);

impl StageId {
    pub fn index(self) -> usize {
        self.0
    }
}

/// Runtime lane selected during physical planning. Device handles and streams
/// remain runtime-owned and are deliberately absent from this description.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionLane {
    Io,
    Cpu,
    Transfer,
    Device { class: DeviceClass, ordinal: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelStage {
    Decode,
    Sample,
    Batch,
}

/// Where a physical kernel exposes parallel work. This lets the scheduler
/// distinguish parallelizing samples from parallelizing one batch or device
/// invocation, and helps avoid nested CPU oversubscription.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ParallelismClass {
    #[default]
    Serial,
    AcrossSamples,
    WithinBatch,
    Device,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransferKind {
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
}

/// Physical operation category. Domain-specific operation details are held by
/// the associated type-erased operator, when present.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhysicalNodeKind {
    Sampler,
    Source,
    Kernel(KernelStage),
    Batch,
    Transfer(TransferKind),
    Cache,
    Sink,
}

impl fmt::Display for PhysicalNodeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sampler => f.write_str("Sampler"),
            Self::Source => f.write_str("Source"),
            Self::Kernel(KernelStage::Decode) => f.write_str("Decode"),
            Self::Kernel(KernelStage::Sample) => f.write_str("SampleKernel"),
            Self::Kernel(KernelStage::Batch) => f.write_str("BatchKernel"),
            Self::Batch => f.write_str("Batch"),
            Self::Transfer(TransferKind::HostToDevice) => f.write_str("Transfer(H2D)"),
            Self::Transfer(TransferKind::DeviceToHost) => f.write_str("Transfer(D2H)"),
            Self::Transfer(TransferKind::DeviceToDevice) => f.write_str("Transfer(D2D)"),
            Self::Cache => f.write_str("Cache"),
            Self::Sink => f.write_str("Sink"),
        }
    }
}

/// A type-erased domain value. Encoded and decoded values are held in shared
/// ownership so fan-out does not require copying their backing buffers.
pub type TensorBackingVisitor = fn(&dyn Any, &mut dyn FnMut(&Tensor));

#[derive(Clone)]
pub enum ExecutionValue {
    Encoded(Arc<dyn Any + Send + Sync>),
    Decoded(Arc<dyn Any + Send + Sync>),
    DecodedWithTensors(Arc<dyn Any + Send + Sync>, TensorBackingVisitor),
    Tensor(Tensor),
}

impl fmt::Debug for ExecutionValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encoded(_) => f.write_str("Encoded(..)"),
            Self::Decoded(_) | Self::DecodedWithTensors(..) => f.write_str("Decoded(..)"),
            Self::Tensor(tensor) => f.debug_tuple("Tensor").field(tensor).finish(),
        }
    }
}

/// Unit of data flowing between physical stages.
#[derive(Clone, Debug)]
pub struct Morsel {
    pub sequence_id: u64,
    pub source_indices: Vec<usize>,
    pub values: Vec<ExecutionValue>,
    /// Legacy producer-reported logical payload weight. Zero may mean unreported;
    /// never interpret this field as backing allocation capacity or RSS.
    pub bytes: usize,
    pub shape: Option<Vec<usize>>,
    pub dtype: Option<DType>,
    pub residency: MorselResidency,
    pub granularity: ValueGranularity,
}

impl Morsel {
    pub fn new(sequence_id: u64, source_indices: Vec<usize>) -> Self {
        Self {
            sequence_id,
            source_indices,
            values: Vec::new(),
            bytes: 0,
            shape: None,
            dtype: None,
            residency: MorselResidency::Unknown,
            granularity: ValueGranularity::Sample,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MorselResidency {
    Host,
    Device { class: DeviceClass, ordinal: usize },
    Unknown,
}

/// Domain kernel or IO operation attached to a physical node.
pub trait PhysicalOperator: Send + Sync {
    fn name(&self) -> &str;
    fn execute(&self, morsel: Morsel) -> RuntimeResult<Morsel>;

    /// Opt in when unary execution is equivalent to execute_inputs.
    fn supports_direct_unary(&self) -> bool {
        false
    }

    /// Optional workspace for a directly invoked unary kernel. The mutable
    /// workspace borrow is confined to this call; outputs must own storage.
    fn workspace_type(&self) -> Option<TypeId> {
        None
    }

    fn new_workspace(&self) -> Box<dyn Any + Send + Sync> {
        Box::new(())
    }

    fn execute_in_workspace(
        &self,
        input: Morsel,
        _workspace: &mut (dyn Any + Send + Sync),
    ) -> RuntimeResult<Morsel> {
        self.execute(input)
    }

    /// Addressable output bytes allocated by a managed kernel. Returning
    /// None leaves allocations by this operator outside managed accounting.
    fn managed_output_bytes(&self, _inputs: &[Morsel]) -> RuntimeResult<Option<usize>> {
        Ok(None)
    }

    /// Report the backing created by a kernel with a managed output bound.
    /// Opaque envelopes can override this to expose their tensors.
    fn visit_managed_output(&self, output: &Morsel, visit: &mut dyn FnMut(&Tensor)) {
        for value in &output.values {
            match value {
                ExecutionValue::Tensor(tensor) => visit(tensor),
                ExecutionValue::DecodedWithTensors(value, tensors) => {
                    tensors(value.as_ref(), visit)
                }
                _ => {}
            }
        }
    }

    /// Ordered inputs for a join. Unary operators reject unexpected arity.
    fn execute_inputs(&self, mut inputs: Vec<Morsel>) -> RuntimeResult<Morsel> {
        if inputs.len() != 1 {
            return Err(RuntimeError::Message(format!(
                "{} requires one input, got {}",
                self.name(),
                inputs.len()
            )));
        }
        self.execute(inputs.pop().expect("checked unary input"))
    }
}

/// An output boundary with a known storage effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhysicalStorageEffect {
    #[default]
    Unspecified,
    SourceRead,
    View,
    Materialize,
    Copy,
    Transfer,
}

/// A bound operator and the resources it needs at runtime.
pub struct PhysicalNodeSpec {
    pub kind: PhysicalNodeKind,
    pub lane: ExecutionLane,
    pub operator: Option<Arc<dyn PhysicalOperator>>,
    pub selection: Option<crate::pipeline::graph::PlacementCandidate>,
    pub storage_effect: PhysicalStorageEffect,
    /// Destination lane for a transfer node. Transfer execution itself runs on
    /// the transfer lane; the target remains explicit for planning/runtime.
    pub transfer_target: Option<ExecutionLane>,
    /// Estimated payload size from placement cost analysis, when known.
    pub estimated_transfer_bytes: Option<u64>,
    pub parallelism: ParallelismClass,
    pub memory_requirements: KernelMemoryRequirements,
    pub estimated_output_bytes: Option<usize>,
    /// Domain proof that applying this unary kernel per sample is equivalent
    /// to applying it after stacking. Stage classification alone is insufficient.
    pub batch_lift_equivalent: bool,
}

impl PhysicalNodeSpec {
    pub fn new(kind: PhysicalNodeKind, lane: ExecutionLane) -> Self {
        Self {
            kind,
            lane,
            operator: None,
            selection: None,
            storage_effect: match kind {
                PhysicalNodeKind::Source => PhysicalStorageEffect::SourceRead,
                PhysicalNodeKind::Batch => PhysicalStorageEffect::Materialize,
                PhysicalNodeKind::Transfer(_) => PhysicalStorageEffect::Transfer,
                _ => PhysicalStorageEffect::Unspecified,
            },
            transfer_target: None,
            estimated_transfer_bytes: None,
            parallelism: ParallelismClass::Serial,
            memory_requirements: KernelMemoryRequirements::default(),
            estimated_output_bytes: None,
            batch_lift_equivalent: false,
        }
    }

    /// Authorize lifting across a stack barrier only; never across another kernel.
    pub fn with_batch_lift_equivalence(mut self) -> Self {
        self.batch_lift_equivalent = true;
        self
    }

    pub fn with_operator(mut self, operator: Arc<dyn PhysicalOperator>) -> Self {
        self.operator = Some(operator);
        self
    }

    pub fn with_transfer_target(mut self, target: ExecutionLane) -> Self {
        self.transfer_target = Some(target);
        self
    }

    pub fn with_estimated_transfer_bytes(mut self, bytes: u64) -> Self {
        self.estimated_transfer_bytes = Some(bytes);
        self
    }

    pub fn with_parallelism(mut self, parallelism: ParallelismClass) -> Self {
        self.parallelism = parallelism;
        self
    }

    pub fn with_memory_requirements(mut self, requirements: KernelMemoryRequirements) -> Self {
        self.memory_requirements = requirements;
        self
    }

    pub fn with_estimated_output_bytes(mut self, bytes: usize) -> Self {
        self.estimated_output_bytes = Some(bytes);
        self
    }
}

#[derive(Clone)]
pub struct PhysicalNode {
    pub id: StageId,
    pub logical_id: Option<NodeId>,
    pub kind: PhysicalNodeKind,
    pub lane: ExecutionLane,
    pub inputs: Vec<StageId>,
    /// Number of graph edges that consume this node's result, plus one for a
    /// root result retained by the caller.
    pub last_use_count: usize,
    pub operator: Option<Arc<dyn PhysicalOperator>>,
    pub selection: Option<crate::pipeline::graph::PlacementCandidate>,
    pub storage_effect: PhysicalStorageEffect,
    pub transfer_target: Option<ExecutionLane>,
    pub estimated_transfer_bytes: Option<u64>,
    pub parallelism: ParallelismClass,
    pub memory_requirements: KernelMemoryRequirements,
    pub estimated_output_bytes: Option<usize>,
    /// Domain proof that applying this unary kernel per sample is equivalent
    /// to applying it after stacking. Stage classification alone is insufficient.
    pub batch_lift_equivalent: bool,
}

/// Runtime graph facts in execution order, including synthetic nodes.
#[derive(Clone, Debug, PartialEq)]
#[cfg(test)]
pub(crate) struct ScheduleInfo {
    pub root: StageId,
    pub nodes: Vec<ScheduleStageInfo>,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg(test)]
pub(crate) struct ScheduleStageInfo {
    pub id: StageId,
    pub logical_id: Option<NodeId>,
    pub kind: PhysicalNodeKind,
    pub lane: ExecutionLane,
    pub inputs: Vec<StageId>,
    pub last_use_count: usize,
    pub operator: Option<String>,
    pub selection: Option<crate::pipeline::graph::PlacementCandidate>,
    pub storage_effect: PhysicalStorageEffect,
    pub transfer_target: Option<ExecutionLane>,
    pub estimated_transfer_bytes: Option<u64>,
    pub parallelism: ParallelismClass,
}

impl fmt::Debug for PhysicalNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhysicalNode")
            .field("id", &self.id)
            .field("logical_id", &self.logical_id)
            .field("kind", &self.kind)
            .field("lane", &self.lane)
            .field("inputs", &self.inputs)
            .field("last_use_count", &self.last_use_count)
            .field("operator", &self.operator.as_ref().map(|op| op.name()))
            .field("transfer_target", &self.transfer_target)
            .field("estimated_transfer_bytes", &self.estimated_transfer_bytes)
            .field("parallelism", &self.parallelism)
            .field("memory_requirements", &self.memory_requirements)
            .field("estimated_output_bytes", &self.estimated_output_bytes)
            .finish()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ScheduleError {
    #[error("DAG execution cancelled")]
    Cancelled,
    #[error(
        "node p{node} reported logical output bytes exceed single-value limit after allocation: {bytes} > {limit}; not a queue limit or managed executor budget"
    )]
    ValueLogicalLimit {
        node: usize,
        bytes: usize,
        limit: usize,
    },
    #[error("node p{node}: {source}")]
    MemoryAccounting {
        node: usize,
        #[source]
        source: crate::runtime::memory::MemoryAccountingError,
    },

    #[error("physical graph has no root")]
    MissingRoot,
    #[error("physical node id {0} is outside the graph")]
    InvalidNode(usize),
    #[error("physical graph contains a cycle through node {0}")]
    Cycle(usize),
    #[error("unsupported physical graph execution: {0}")]
    UnsupportedExecutionShape(String),
    #[error("physical operator failed: {0}")]
    Operator(#[from] RuntimeError),
}

/// A runtime schedule. Only unfinished schedules allow structural changes.
#[derive(Clone, Default)]
pub struct ExecutableGraph<S = Prepared> {
    state: S,
    nodes: Vec<PhysicalNode>,
    root: Option<StageId>,
}

impl ExecutableGraph<()> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(
        &mut self,
        logical_id: Option<NodeId>,
        spec: PhysicalNodeSpec,
        inputs: impl IntoIterator<Item = StageId>,
    ) -> StageId {
        let id = StageId(self.nodes.len());
        self.nodes.push(PhysicalNode {
            id,
            logical_id,
            kind: spec.kind,
            lane: spec.lane,
            inputs: inputs.into_iter().collect(),
            last_use_count: 0,
            operator: spec.operator,
            selection: spec.selection,
            storage_effect: spec.storage_effect,
            transfer_target: spec.transfer_target,
            estimated_transfer_bytes: spec.estimated_transfer_bytes,
            parallelism: spec.parallelism,
            memory_requirements: spec.memory_requirements,
            estimated_output_bytes: spec.estimated_output_bytes,
            batch_lift_equivalent: spec.batch_lift_equivalent,
        });
        id
    }

    pub fn set_root(&mut self, root: StageId) -> Result<(), ScheduleError> {
        self.node(root)?;
        self.root = Some(root);
        Ok(())
    }
}
impl<S> ExecutableGraph<S> {
    pub fn root(&self) -> Result<StageId, ScheduleError> {
        self.root.ok_or(ScheduleError::MissingRoot)
    }

    pub fn nodes(&self) -> &[PhysicalNode] {
        &self.nodes
    }

    pub fn node(&self, id: StageId) -> Result<&PhysicalNode, ScheduleError> {
        self.nodes.get(id.0).ok_or(ScheduleError::InvalidNode(id.0))
    }
}
impl ExecutableGraph<()> {
    pub fn set_operator(
        &mut self,
        id: StageId,
        operator: Arc<dyn PhysicalOperator>,
    ) -> Result<(), ScheduleError> {
        self.nodes
            .get_mut(id.index())
            .ok_or(ScheduleError::InvalidNode(id.index()))?
            .operator = Some(operator);
        Ok(())
    }
}
impl<S> ExecutableGraph<S> {
    pub fn execution_order(&self) -> Result<Vec<StageId>, ScheduleError> {
        self.topological_order()
    }
}
impl ExecutableGraph<()> {
    /// Add explicit transfer nodes for host/device lane changes on the
    /// input edges, including DAG branches. Host I/O and CPU share residency.
    pub fn insert_transfers_for_lane_changes(&mut self) -> Result<Vec<StageId>, ScheduleError> {
        let order = self.topological_order()?;
        let original_len = self.nodes.len();
        let mut inserted = Vec::new();
        for consumer in order {
            if consumer.index() >= original_len {
                continue;
            }
            let consumer_lane = self.node(consumer)?.lane.clone();
            let inputs = self.node(consumer)?.inputs.clone();
            for (input_position, input) in inputs.into_iter().enumerate() {
                let producer_lane = output_lane(self.node(input)?);
                let Some(kind) = transfer_for_lanes(&producer_lane, &consumer_lane) else {
                    continue;
                };
                let transfer = self.add_node(
                    None,
                    PhysicalNodeSpec::new(
                        PhysicalNodeKind::Transfer(kind),
                        ExecutionLane::Transfer,
                    )
                    .with_transfer_target(consumer_lane.clone()),
                    [input],
                );
                self.nodes[consumer.index()].inputs[input_position] = transfer;
                inserted.push(transfer);
            }
        }
        self.validate()?;
        Ok(inserted)
    }

    pub fn set_transfer_estimate(&mut self, id: StageId, bytes: u64) -> Result<(), ScheduleError> {
        let node = self
            .nodes
            .get_mut(id.index())
            .ok_or(ScheduleError::InvalidNode(id.index()))?;
        if !matches!(node.kind, PhysicalNodeKind::Transfer(_)) {
            return Err(ScheduleError::UnsupportedExecutionShape(format!(
                "p{} is not a transfer node",
                id.index()
            )));
        }
        node.estimated_transfer_bytes = Some(bytes);
        Ok(())
    }

    /// Materialize an implicit sequential sampler before source reads when a
    /// logical plan has no explicit index operation nodes.
    fn ensure_sampler_before_source(&mut self) -> Result<(), ScheduleError> {
        if self
            .nodes
            .iter()
            .any(|node| node.kind == PhysicalNodeKind::Sampler)
        {
            return Ok(());
        }
        let source = self
            .nodes
            .iter()
            .find(|node| node.kind == PhysicalNodeKind::Source)
            .map(|node| node.id)
            .ok_or_else(|| {
                ScheduleError::UnsupportedExecutionShape(
                    "cannot insert sampler because graph has no source".to_string(),
                )
            })?;
        let inputs = std::mem::take(&mut self.nodes[source.0].inputs);
        let sampler = self.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sampler, ExecutionLane::Cpu),
            inputs,
        );
        self.nodes[source.0].inputs = vec![sampler];
        Ok(())
    }

    pub fn arrange_stages(&mut self) -> Result<Vec<StageId>, ScheduleError> {
        self.move_samplers_before_source()?;
        self.move_batch_kernels_after_batch()?;
        self.ensure_sampler_before_source()?;
        self.validate_order()
    }

    pub fn validate(&mut self) -> Result<(), ScheduleError> {
        self.validate_order().map(|_| ())
    }

    pub(crate) fn validate_order(&mut self) -> Result<Vec<StageId>, ScheduleError> {
        let root = self.root()?;
        self.node(root)?;
        let mut consumers = vec![0usize; self.nodes.len()];
        for node in &self.nodes {
            match node.kind {
                PhysicalNodeKind::Transfer(_) => {
                    if node.lane != ExecutionLane::Transfer
                        || node.transfer_target.is_none()
                        || node.inputs.len() != 1
                    {
                        return Err(ScheduleError::UnsupportedExecutionShape(format!(
                            "p{} transfer requires one input, a Transfer lane, and an explicit target",
                            node.id.index()
                        )));
                    }
                    let source_lane = output_lane(self.node(node.inputs[0])?);
                    let expected = transfer_for_lanes(
                        &source_lane,
                        node.transfer_target
                            .as_ref()
                            .expect("checked transfer target"),
                    );
                    if expected
                        != Some(match node.kind {
                            PhysicalNodeKind::Transfer(kind) => kind,
                            _ => unreachable!(),
                        })
                    {
                        return Err(ScheduleError::UnsupportedExecutionShape(format!(
                            "p{} transfer kind does not match its source and target lanes",
                            node.id.index()
                        )));
                    }
                }
                _ if node.transfer_target.is_some() => {
                    return Err(ScheduleError::UnsupportedExecutionShape(format!(
                        "p{} has a transfer target but is not a transfer node",
                        node.id.index()
                    )));
                }
                _ if node.estimated_transfer_bytes.is_some() => {
                    return Err(ScheduleError::UnsupportedExecutionShape(format!(
                        "p{} has a transfer estimate but is not a transfer node",
                        node.id.index()
                    )));
                }
                _ => {}
            }
            for input in &node.inputs {
                let producer = self.node(*input)?;
                if let PhysicalNodeKind::Transfer(_) = producer.kind {
                    let target = producer.transfer_target.as_ref().ok_or_else(|| {
                        ScheduleError::UnsupportedExecutionShape(format!(
                            "p{} transfer requires an explicit target",
                            producer.id.index()
                        ))
                    })?;
                    if !lanes_match(target, &node.lane) {
                        return Err(ScheduleError::UnsupportedExecutionShape(format!(
                            "transfer p{} targets {target:?}, but consumer p{} runs on {:?}",
                            producer.id.index(),
                            node.id.index(),
                            node.lane
                        )));
                    }
                }
                consumers[input.0] += 1;
            }
        }
        consumers[root.0] += 1;
        for (node, uses) in self.nodes.iter_mut().zip(consumers) {
            node.last_use_count = uses;
        }
        self.topological_order()
    }
}
impl<S> ExecutableGraph<S> {
    #[cfg(test)]
    fn inspect_order(&self, order: &[StageId]) -> Result<ScheduleInfo, ScheduleError> {
        let nodes = order
            .iter()
            .map(|&id| {
                let node = self.node(id)?;
                Ok(ScheduleStageInfo {
                    id,
                    logical_id: node.logical_id,
                    kind: node.kind,
                    lane: node.lane.clone(),
                    inputs: node.inputs.clone(),
                    last_use_count: node.last_use_count,
                    operator: node.operator.as_ref().map(|op| op.name().to_owned()),
                    selection: node.selection.clone(),
                    storage_effect: node.storage_effect,
                    transfer_target: node.transfer_target.clone(),
                    estimated_transfer_bytes: node.estimated_transfer_bytes,
                    parallelism: node.parallelism,
                })
            })
            .collect::<Result<_, ScheduleError>>()?;
        Ok(ScheduleInfo {
            root: self.root()?,
            nodes,
        })
    }

    fn topological_order(&self) -> Result<Vec<StageId>, ScheduleError> {
        let mut state = vec![0u8; self.nodes.len()];
        fn visit(
            id: StageId,
            nodes: &[PhysicalNode],
            state: &mut [u8],
            out: &mut Vec<StageId>,
        ) -> Result<(), ScheduleError> {
            if id.0 >= nodes.len() {
                return Err(ScheduleError::InvalidNode(id.0));
            }
            match state[id.0] {
                1 => return Err(ScheduleError::Cycle(id.0)),
                2 => return Ok(()),
                _ => {}
            }
            state[id.0] = 1;
            for input in &nodes[id.0].inputs {
                visit(*input, nodes, state, out)?;
            }
            state[id.0] = 2;
            out.push(id);
            Ok(())
        }
        let mut out = Vec::new();
        visit(self.root()?, &self.nodes, &mut state, &mut out)?;
        if out.len() != self.nodes.len() {
            let missing = state.iter().position(|state| *state == 0).unwrap_or(0);
            return Err(ScheduleError::UnsupportedExecutionShape(format!(
                "node p{missing} is not reachable from the root"
            )));
        }
        Ok(out)
    }
}
impl ExecutableGraph<()> {
    /// Lift only an explicitly equivalent contiguous suffix across stacking.
    /// Kernel stage describes execution granularity, not semantic commutativity.
    fn move_batch_kernels_after_batch(&mut self) -> Result<(), ScheduleError> {
        let order = self.topological_order()?;
        if self.nodes.iter().any(|node| node.inputs.len() > 1) {
            return Ok(());
        }
        let mut consumers = vec![0usize; self.nodes.len()];
        for node in &self.nodes {
            for input in &node.inputs {
                consumers[input.0] += 1;
            }
        }
        if consumers.iter().any(|count| *count > 1) {
            return Ok(());
        }
        let batches = order
            .iter()
            .enumerate()
            .filter_map(|(index, id)| {
                (self.nodes[id.0].kind == PhysicalNodeKind::Batch).then_some(index)
            })
            .collect::<Vec<_>>();
        if batches.len() != 1 {
            return Ok(());
        }
        let batch_index = batches[0];
        let batch = &self.nodes[order[batch_index].0];
        if batch.lane != ExecutionLane::Cpu || batch.inputs.len() != 1 {
            return Ok(());
        }
        let suffix_start = order[..batch_index]
            .iter()
            .rposition(|id| {
                let node = &self.nodes[id.0];
                node.kind != PhysicalNodeKind::Kernel(KernelStage::Batch)
                    || !node.batch_lift_equivalent
                    || node.inputs.len() != 1
                    || node.lane != batch.lane
            })
            .map_or(0, |position| position + 1);
        let moved = order[suffix_start..batch_index].to_vec();
        if moved.is_empty() {
            return Ok(());
        }

        let mut reordered = order[..suffix_start].to_vec();
        reordered.push(order[batch_index]);
        reordered.extend(moved);
        reordered.extend(order[batch_index + 1..].iter().copied());

        for (position, id) in reordered.iter().copied().enumerate() {
            self.nodes[id.0].inputs = if position == 0 {
                Vec::new()
            } else {
                vec![reordered[position - 1]]
            };
        }
        Ok(())
    }

    fn move_samplers_before_source(&mut self) -> Result<(), ScheduleError> {
        let sources = self
            .nodes
            .iter()
            .filter(|node| node.kind == PhysicalNodeKind::Source)
            .map(|node| node.id)
            .collect::<Vec<_>>();
        for source in sources {
            let mut prefix = Vec::new();
            let mut current = source;
            loop {
                let consumers = self
                    .nodes
                    .iter()
                    .filter(|node| node.inputs.contains(&current))
                    .map(|node| node.id)
                    .collect::<Vec<_>>();
                let [consumer] = consumers.as_slice() else {
                    break;
                };
                if self.nodes[consumer.0].kind != PhysicalNodeKind::Sampler
                    || self.nodes[consumer.0].inputs.len() != 1
                {
                    break;
                }
                prefix.push(*consumer);
                current = *consumer;
            }
            if prefix.is_empty() {
                continue;
            }
            let first = prefix[0];
            let last = *prefix.last().expect("nonempty prefix");
            // Replace uses of the sampler prefix with the source. Preserve
            // every branch edge and keep sampling before physical source I/O.
            for node in &mut self.nodes {
                if node.id == source || prefix.contains(&node.id) {
                    continue;
                }
                for input in &mut node.inputs {
                    if *input == last {
                        *input = source;
                    }
                }
            }
            self.nodes[first.0].inputs = std::mem::take(&mut self.nodes[source.0].inputs);
            self.nodes[source.0].inputs = vec![last];
            if self.root == Some(last) {
                self.root = Some(source);
            }
        }
        Ok(())
    }
}

fn transfer_for_lanes(from: &ExecutionLane, to: &ExecutionLane) -> Option<TransferKind> {
    match (from, to) {
        (ExecutionLane::Cpu | ExecutionLane::Io, ExecutionLane::Device { .. }) => {
            Some(TransferKind::HostToDevice)
        }
        (ExecutionLane::Device { .. }, ExecutionLane::Cpu | ExecutionLane::Io) => {
            Some(TransferKind::DeviceToHost)
        }
        (
            ExecutionLane::Device {
                class: from_class,
                ordinal: from,
            },
            ExecutionLane::Device {
                class: to_class,
                ordinal: to,
            },
        ) if from != to || from_class != to_class => Some(TransferKind::DeviceToDevice),
        _ => None,
    }
}

fn output_lane(node: &PhysicalNode) -> ExecutionLane {
    node.transfer_target
        .clone()
        .unwrap_or_else(|| node.lane.clone())
}

fn lanes_match(lhs: &ExecutionLane, rhs: &ExecutionLane) -> bool {
    match (lhs, rhs) {
        (ExecutionLane::Cpu | ExecutionLane::Io, ExecutionLane::Cpu | ExecutionLane::Io) => true,
        (
            ExecutionLane::Device {
                class: lhs_class,
                ordinal: lhs,
            },
            ExecutionLane::Device {
                class: rhs_class,
                ordinal: rhs,
            },
        ) => lhs == rhs && lhs_class == rhs_class,
        _ => false,
    }
}

/// Executes attached operators in topological order. Fan-out shares the
/// morsel's cloneable values; domain operators that mutate backing storage
/// must use copy-on-write or produce a fresh output.
/// Cached scheduling and edge liveness shared by all invocations.
#[derive(Clone)]
pub struct Prepared(Arc<ExecutionSchedule>);

impl ExecutableGraph<()> {
    pub fn prepare(mut self) -> Result<ExecutableGraph, ScheduleError> {
        let order = self.validate_order()?;
        let schedule = ExecutionSchedule::new(&self, &order)?;
        Ok(ExecutableGraph {
            nodes: self.nodes,
            root: self.root,
            state: Prepared(Arc::new(schedule)),
        })
    }
}

impl ExecutableGraph {
    pub(crate) fn scheduled_ids(&self) -> impl ExactSizeIterator<Item = StageId> + '_ {
        self.state.0.nodes.iter().map(|node| node.id)
    }

    /// Explicit per-value and observed per-invocation limits. Checks happen at
    /// node boundaries AFTER allocation; this is not shared budget admission.
    pub fn execute_with_memory_limits(
        &self,
        morsel: Morsel,
        limits: crate::runtime::memory::GraphMemoryLimits,
    ) -> Result<Morsel, ScheduleError> {
        self.execute_reusing(morsel, limits, &mut self.scratch())
    }

    #[cfg(test)]
    pub(crate) fn schedule_info(&self) -> Result<ScheduleInfo, ScheduleError> {
        self.inspect_order(&self.scheduled_ids().collect::<Vec<_>>())
    }
    pub fn execute(&self, morsel: Morsel) -> Result<Morsel, ScheduleError> {
        self.execute_with_memory_limits(morsel, Default::default())
    }

    pub(crate) fn scratch(&self) -> GraphScratch {
        GraphScratch::new(self.nodes.len(), self.state.0.workspace_count)
    }

    pub(crate) fn execute_reusing(
        &self,
        morsel: Morsel,
        limits: crate::runtime::memory::GraphMemoryLimits,
        scratch: &mut GraphScratch,
    ) -> Result<Morsel, ScheduleError> {
        self.execute_reusing_with_budget(morsel, limits, scratch, None, None)
    }

    pub(crate) fn execute_reusing_with_budget(
        &self,
        morsel: Morsel,
        limits: crate::runtime::memory::GraphMemoryLimits,
        scratch: &mut GraphScratch,
        reservation: Option<&mut crate::runtime::memory::MemoryReservation>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Morsel, ScheduleError> {
        execute_graph(
            self,
            &self.state.0,
            morsel,
            limits,
            scratch,
            reservation,
            cancelled,
        )
    }
}

struct ScheduledNode {
    id: StageId,
    input_slots: Vec<usize>,
    direct_unary: bool,
    workspace: Option<usize>,
}

struct ExecutionSchedule {
    root: usize,
    nodes: Vec<ScheduledNode>,
    initial_uses: Vec<usize>,
    entry_uses: usize,
    workspace_count: usize,
}

impl ExecutionSchedule {
    fn new(graph: &ExecutableGraph<()>, order: &[StageId]) -> Result<Self, ScheduleError> {
        for id in order {
            let node = graph.node(*id)?;
            if matches!(node.kind, PhysicalNodeKind::Transfer(_)) {
                if node.operator.is_none() {
                    return Err(ScheduleError::UnsupportedExecutionShape(format!(
                        "transfer p{} has no bound operator",
                        id.index(),
                    )));
                }
                continue;
            }
            for input in &node.inputs {
                let producer = graph.node(*input)?;
                if transfer_for_lanes(&output_lane(producer), &node.lane).is_some() {
                    return Err(ScheduleError::UnsupportedExecutionShape(format!(
                        "edge p{} → p{} needs an explicit bound transfer",
                        input.index(),
                        id.index(),
                    )));
                }
            }
        }
        let workspace_slots = crate::runtime::memory::MemoryPlanner::workspace_slots(
            order.iter().filter_map(|&id| {
                let node = &graph.nodes[id.index()];
                let operator = node.operator.as_ref()?;
                if node.inputs.len() > 1 || !operator.supports_direct_unary() {
                    return None;
                }
                Some((id, operator.workspace_type()?))
            }),
        );
        let workspace_count = workspace_slots.values().max().map_or(0, |&slot| slot + 1);
        let nodes: Vec<_> = order
            .iter()
            .map(|&id| {
                let node = &graph.nodes[id.index()];
                ScheduledNode {
                    id,
                    workspace: workspace_slots.get(&id).copied(),
                    input_slots: node.inputs.iter().map(|id| id.index()).collect(),
                    direct_unary: node
                        .operator
                        .as_ref()
                        .is_none_or(|op| op.supports_direct_unary()),
                }
            })
            .collect();
        let initial_uses = graph.nodes.iter().map(|node| node.last_use_count).collect();
        Ok(Self {
            root: graph.root()?.index(),
            entry_uses: nodes
                .iter()
                .filter(|node| node.input_slots.is_empty())
                .count(),
            nodes,
            initial_uses,
            workspace_count,
        })
    }
}

pub(crate) struct GraphScratch {
    remaining_uses: Vec<usize>,
    outputs: Vec<Option<Morsel>>,
    workspaces: Vec<Option<Box<dyn Any + Send + Sync>>>,
}

impl GraphScratch {
    fn new(slots: usize, workspace_count: usize) -> Self {
        Self {
            remaining_uses: vec![0; slots],
            outputs: vec![None; slots],
            workspaces: Vec::from_fn(workspace_count, |_| None),
        }
    }
}

enum NodeInputs {
    Direct(Morsel),
    Ordered(Vec<Morsel>),
}

impl NodeInputs {
    fn as_slice(&self) -> &[Morsel] {
        match self {
            Self::Direct(input) => std::slice::from_ref(input),
            Self::Ordered(inputs) => inputs,
        }
    }
}

fn execute_graph(
    graph: &ExecutableGraph,
    schedule: &ExecutionSchedule,
    morsel: Morsel,
    limits: crate::runtime::memory::GraphMemoryLimits,
    scratch: &mut GraphScratch,
    mut reservation: Option<&mut crate::runtime::memory::MemoryReservation>,
    cancelled: Option<&AtomicBool>,
) -> Result<Morsel, ScheduleError> {
    let GraphScratch {
        remaining_uses,
        outputs,
        workspaces,
    } = scratch;
    remaining_uses.copy_from_slice(&schedule.initial_uses);
    // Release retained outputs on success, error, and unwind.
    let mut slots = DropGuard::new(outputs, |outputs| outputs.fill_with(|| None));
    let observe = limits.max_observed_live_backing_bytes.is_some();
    let mut managed_backings = crate::runtime::memory::ManagedBackings::default();
    let mut tracked_managed_output = false;
    let mut entry_value = Some(morsel);
    let mut entry_uses = schedule.entry_uses;
    for scheduled in &schedule.nodes {
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(ScheduleError::Cancelled);
        }
        let id = scheduled.id;
        let node = &graph.nodes[id.index()];
        let mut take_input = |slot_index| {
            remaining_uses[slot_index] -= 1;
            let slot: &mut Option<Morsel> = &mut slots[slot_index];
            let value = if remaining_uses[slot_index] == 0 {
                slot.take()
            } else {
                slot.clone()
            };
            value.ok_or_else(|| {
                ScheduleError::UnsupportedExecutionShape(format!(
                    "input p{slot_index} has no execution value"
                ))
            })
        };
        let inputs = match scheduled.input_slots.as_slice() {
            [] => {
                entry_uses -= 1;
                let entry = if entry_uses == 0 {
                    entry_value.take()
                } else {
                    entry_value.clone()
                }
                .expect("scheduled graph entry");
                if scheduled.direct_unary {
                    NodeInputs::Direct(entry)
                } else {
                    NodeInputs::Ordered(vec![entry])
                }
            }
            [slot] if scheduled.direct_unary => NodeInputs::Direct(take_input(*slot)?),
            inputs => NodeInputs::Ordered(
                inputs
                    .iter()
                    .copied()
                    .map(take_input)
                    .collect::<Result<_, _>>()?,
            ),
        };
        if observe {
            observe_graph_memory(
                slots
                    .iter()
                    .filter_map(Option::as_ref)
                    .chain(inputs.as_slice())
                    .chain(entry_value.iter()),
                limits,
                id,
            )?;
        }
        let managed_bound = if let (Some(reservation), Some(operator)) =
            (&reservation, &node.operator)
        {
            let bound = operator.managed_output_bytes(inputs.as_slice())?;
            if let Some(bytes) = bound {
                let remaining = reservation.bytes() - managed_backings.live_bytes();
                if bytes > remaining {
                    return Err(ScheduleError::UnsupportedExecutionShape(format!(
                        "p{} ({}) requires {bytes} managed output bytes before allocation; {remaining} bytes remain in this morsel's reservation",
                        id.index(),
                        operator.name(),
                    )));
                }
            }
            bound
        } else {
            None
        };
        let value = match (inputs, &node.operator) {
            (NodeInputs::Direct(input), Some(operator)) => match scheduled.workspace {
                Some(slot) => {
                    let workspace =
                        workspaces[slot].get_or_insert_with(|| operator.new_workspace());
                    operator.execute_in_workspace(input, workspace.as_mut())?
                }
                None => operator.execute(input)?,
            },
            (NodeInputs::Direct(input), None) => input,
            (NodeInputs::Ordered(inputs), Some(operator)) => operator.execute_inputs(inputs)?,
            (NodeInputs::Ordered(_), None) => {
                return Err(ScheduleError::UnsupportedExecutionShape(format!(
                    "multi-input node p{} requires an operator",
                    id.index(),
                )));
            }
        };
        if let (Some(bound), Some(operator)) = (managed_bound, &node.operator) {
            tracked_managed_output = true;
            let mut allocated = 0usize;
            operator.visit_managed_output(&value, &mut |tensor| {
                allocated = allocated.saturating_add(managed_backings.insert(tensor));
            });
            if allocated > bound {
                return Err(ScheduleError::UnsupportedExecutionShape(format!(
                    "p{} ({}) allocated {allocated} managed backing bytes above its declared bound of {bound}",
                    id.index(),
                    operator.name(),
                )));
            }
        }
        if value.bytes > limits.max_value_logical_bytes {
            return Err(ScheduleError::ValueLogicalLimit {
                node: id.index(),
                bytes: value.bytes,
                limit: limits.max_value_logical_bytes,
            });
        }
        if observe {
            observe_graph_memory(
                slots
                    .iter()
                    .filter_map(Option::as_ref)
                    .chain(std::iter::once(&value))
                    .chain(entry_value.iter()),
                limits,
                id,
            )?;
        }
        slots[id.index()] = Some(value);
    }
    let output = slots[schedule.root]
        .take()
        .ok_or(ScheduleError::MissingRoot)?;
    drop(slots);
    if tracked_managed_output && let Some(reservation) = &mut reservation {
        reservation.shrink_to(managed_backings.live_bytes());
    }
    Ok(output)
}

fn observe_graph_memory<'a>(
    morsels: impl IntoIterator<Item = &'a Morsel>,
    limits: crate::runtime::memory::GraphMemoryLimits,
    node: StageId,
) -> Result<(), ScheduleError> {
    let snapshot = crate::runtime::memory::observe_live_morsels(morsels);
    if let Some(limit) = limits.max_observed_live_backing_bytes {
        snapshot
            .check_observed_limit(limit)
            .map_err(|source| ScheduleError::MemoryAccounting {
                node: node.index(),
                source,
            })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::runtime::schedule::*;
    fn stage(
        graph: &mut ExecutableGraph<()>,
        kind: PhysicalNodeKind,
        inputs: impl IntoIterator<Item = StageId>,
    ) -> StageId {
        graph.add_node(
            Some(NodeId(graph.nodes().len())),
            PhysicalNodeSpec::new(kind, ExecutionLane::Cpu),
            inputs,
        )
    }

    struct AddBytes;

    impl PhysicalOperator for AddBytes {
        fn name(&self) -> &str {
            "AddBytes"
        }

        fn execute(&self, mut morsel: Morsel) -> RuntimeResult<Morsel> {
            morsel.bytes += 16;
            Ok(morsel)
        }
    }

    struct OrderedJoin;
    impl PhysicalOperator for OrderedJoin {
        fn name(&self) -> &str {
            "OrderedJoin"
        }
        fn execute(&self, _input: Morsel) -> RuntimeResult<Morsel> {
            panic!("join must use input ports")
        }
        fn execute_inputs(&self, inputs: Vec<Morsel>) -> RuntimeResult<Morsel> {
            assert_eq!(inputs.len(), 3);
            assert_eq!(inputs[0].bytes, 32);
            assert_eq!(inputs[1].bytes, 16);
            assert_eq!(inputs[2].bytes, 16);
            let mut output = inputs[0].clone();
            output.bytes = inputs.iter().map(|input| input.bytes).sum();
            Ok(output)
        }
    }

    #[test]
    fn diamond_scheduling_and_execution_preserve_shared_inputs_and_ordered_ports() {
        let mut graph = ExecutableGraph::new();
        let source = stage(&mut graph, PhysicalNodeKind::Source, []);
        let shared = stage(
            &mut graph,
            PhysicalNodeKind::Kernel(KernelStage::Sample),
            [source],
        );
        let left = stage(
            &mut graph,
            PhysicalNodeKind::Kernel(KernelStage::Sample),
            [shared],
        );
        let join = stage(&mut graph, PhysicalNodeKind::Sink, [left, shared, shared]);
        graph.set_root(join).unwrap();

        graph.nodes[shared.index()].operator = Some(Arc::new(AddBytes));
        graph.nodes[left.index()].operator = Some(Arc::new(AddBytes));
        graph.nodes[join.index()].operator = Some(Arc::new(OrderedJoin));
        graph.validate().unwrap();
        assert_eq!(graph.node(shared).unwrap().last_use_count, 3);

        let graph = graph.prepare().unwrap();
        let mut scratch = graph.scratch();
        let result = graph
            .execute_reusing(Morsel::new(9, vec![4, 8]), Default::default(), &mut scratch)
            .unwrap();
        assert_eq!(result.bytes, 64);
        assert_eq!(result.source_indices, [4, 8]);

        assert_eq!(
            graph
                .execute_reusing(Morsel::new(10, vec![1]), Default::default(), &mut scratch)
                .unwrap()
                .bytes,
            64
        );
    }

    #[test]
    fn reusable_slots_release_shared_values_after_errors_and_panics() {
        struct Fail;
        impl PhysicalOperator for Fail {
            fn name(&self) -> &str {
                "Fail"
            }
            fn execute(&self, input: Morsel) -> RuntimeResult<Morsel> {
                assert_ne!(input.sequence_id, 1, "test unwind");
                Err(RuntimeError::Message("test error".to_owned()))
            }
            fn supports_direct_unary(&self) -> bool {
                true
            }
        }
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Cpu),
            [],
        );
        let fail = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Sample),
                ExecutionLane::Cpu,
            )
            .with_operator(Arc::new(Fail)),
            [source],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sink, ExecutionLane::Cpu),
            [fail, source],
        );
        graph.set_root(sink).unwrap();
        let prepared = graph.prepare().unwrap();
        let mut scratch = prepared.scratch();
        for sequence in [0, 1] {
            let mut morsel = Morsel::new(sequence, vec![]);
            let backing = Arc::new(vec![42u8]);
            let weak = Arc::downgrade(&backing);
            morsel.values.push(ExecutionValue::Encoded(backing));
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                prepared.execute_reusing(morsel, Default::default(), &mut scratch)
            }));
            if sequence == 0 {
                assert!(outcome.unwrap().is_err());
            } else {
                assert!(outcome.is_err());
            }
            assert!(scratch.outputs.iter().all(Option::is_none));
            assert!(weak.upgrade().is_none());
        }
    }

    #[test]
    fn multi_input_node_without_join_operator_fails_explicitly() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Cpu),
            [],
        );
        let join = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sink, ExecutionLane::Cpu),
            [source, source],
        );
        graph.set_root(join).unwrap();
        assert!(
            graph
                .prepare()
                .unwrap()
                .execute(Morsel::new(0, vec![]))
                .unwrap_err()
                .to_string()
                .contains("requires an operator")
        );
    }

    #[test]
    fn stage_scheduling_preserves_edges_and_computes_last_uses() {
        let mut graph = ExecutableGraph::new();
        let source = stage(&mut graph, PhysicalNodeKind::Source, []);
        let sample = stage(
            &mut graph,
            PhysicalNodeKind::Kernel(KernelStage::Sample),
            [source],
        );
        let batch = stage(&mut graph, PhysicalNodeKind::Batch, [sample]);
        let sink = stage(&mut graph, PhysicalNodeKind::Sink, [batch]);
        graph.set_root(sink).unwrap();

        let mut physical = graph;
        physical.validate_order().unwrap();

        assert_eq!(physical.nodes()[0].last_use_count, 1);
    }

    #[test]
    fn graph_executor_preserves_morsel_metadata() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Io)
                .with_operator(Arc::new(AddBytes)),
            [],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sink, ExecutionLane::Cpu),
            [source],
        );
        graph.set_root(sink).unwrap();

        let morsel = Morsel::new(42, vec![7, 3]);

        let output = graph.prepare().unwrap().execute(morsel).unwrap();
        assert_eq!(output.sequence_id, 42);
        assert_eq!(output.source_indices, [7, 3]);
        assert_eq!(output.bytes, 16);
    }

    #[test]
    fn batch_kernels_are_placed_after_the_batch_barrier() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Io),
            [],
        );
        let sample = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Sample),
                ExecutionLane::Cpu,
            ),
            [source],
        );
        let batch_kernel = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Batch),
                ExecutionLane::Cpu,
            )
            .with_batch_lift_equivalence(),
            [sample],
        );
        let batch = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Batch, ExecutionLane::Cpu),
            [batch_kernel],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sink, ExecutionLane::Cpu),
            [batch],
        );
        graph.set_root(sink).unwrap();

        graph.move_batch_kernels_after_batch().unwrap();

        assert_eq!(
            graph.topological_order().unwrap(),
            vec![source, sample, batch, batch_kernel, sink]
        );
    }

    #[test]
    fn batch_stage_alone_does_not_authorize_lifting() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Cpu),
            [],
        );
        let kernel = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Batch),
                ExecutionLane::Cpu,
            ),
            [source],
        );
        let batch = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Batch, ExecutionLane::Cpu),
            [kernel],
        );
        graph.set_root(batch).unwrap();
        graph.move_batch_kernels_after_batch().unwrap();
        assert_eq!(graph.topological_order().unwrap(), [source, kernel, batch]);
    }

    #[test]
    fn lifting_never_crosses_an_intervening_sample_transform() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Cpu),
            [],
        );
        let before = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Batch),
                ExecutionLane::Cpu,
            )
            .with_batch_lift_equivalence(),
            [source],
        );
        let sample = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Sample),
                ExecutionLane::Cpu,
            ),
            [before],
        );
        let after = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Batch),
                ExecutionLane::Cpu,
            )
            .with_batch_lift_equivalence(),
            [sample],
        );
        let batch = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Batch, ExecutionLane::Cpu),
            [after],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sink, ExecutionLane::Cpu),
            [batch],
        );
        graph.set_root(sink).unwrap();
        graph.move_batch_kernels_after_batch().unwrap();
        assert_eq!(
            graph.topological_order().unwrap(),
            [source, before, sample, batch, after, sink]
        );
    }

    #[test]
    fn lifting_preserves_shared_dependencies() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Cpu),
            [],
        );
        let shared = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Kernel(KernelStage::Batch),
                ExecutionLane::Cpu,
            )
            .with_batch_lift_equivalence(),
            [source],
        );
        let batch = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Batch, ExecutionLane::Cpu),
            [shared],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sink, ExecutionLane::Cpu),
            [batch, shared],
        );
        graph.set_root(sink).unwrap();
        let original = graph.topological_order().unwrap();
        graph.move_batch_kernels_after_batch().unwrap();
        assert_eq!(graph.topological_order().unwrap(), original);
        assert_eq!(graph.node(batch).unwrap().inputs, [shared]);
        assert_eq!(graph.node(sink).unwrap().inputs, [batch, shared]);
    }

    #[test]
    fn index_nodes_lower_to_sampler_before_source_reads() {
        let mut graph = ExecutableGraph::new();
        let source = stage(&mut graph, PhysicalNodeKind::Source, []);
        let index = stage(&mut graph, PhysicalNodeKind::Sampler, [source]);
        let sample = stage(
            &mut graph,
            PhysicalNodeKind::Kernel(KernelStage::Sample),
            [index],
        );
        let batch = stage(&mut graph, PhysicalNodeKind::Batch, [sample]);
        let sink = stage(&mut graph, PhysicalNodeKind::Sink, [batch]);
        graph.set_root(sink).unwrap();

        graph.arrange_stages().unwrap();
        let order = graph.execution_order().unwrap();
        assert_eq!(
            graph.node(order[0]).unwrap().kind,
            PhysicalNodeKind::Sampler
        );
        assert_eq!(graph.node(order[1]).unwrap().kind, PhysicalNodeKind::Source);
    }

    #[test]
    fn lane_changes_insert_explicit_h2d_with_transfer_liveness() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Io),
            [],
        );
        let batch = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Batch, ExecutionLane::Cpu),
            [source],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Sink,
                ExecutionLane::Device {
                    class: DeviceClass::Metal,
                    ordinal: 2,
                },
            ),
            [batch],
        );
        graph.set_root(sink).unwrap();

        let transfers = graph.insert_transfers_for_lane_changes().unwrap();
        assert_eq!(transfers.len(), 1);
        let transfer = graph.node(transfers[0]).unwrap();
        assert_eq!(
            transfer.kind,
            PhysicalNodeKind::Transfer(TransferKind::HostToDevice)
        );
        assert_eq!(transfer.lane, ExecutionLane::Transfer);
        assert_eq!(
            transfer.transfer_target,
            Some(ExecutionLane::Device {
                class: DeviceClass::Metal,
                ordinal: 2
            })
        );
        assert_eq!(transfer.inputs, [batch]);
        assert_eq!(graph.node(batch).unwrap().last_use_count, 1);
        graph.set_transfer_estimate(transfers[0], 512).unwrap();
    }

    #[test]
    fn prepared_dag_rejects_missing_and_unbound_transfers() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Io),
            [],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Sink,
                ExecutionLane::Device {
                    class: DeviceClass::Metal,
                    ordinal: 0,
                },
            ),
            [source],
        );
        graph.set_root(sink).unwrap();
        assert!(
            graph
                .clone()
                .prepare()
                .err()
                .unwrap()
                .to_string()
                .contains("needs an explicit bound transfer")
        );
        graph.insert_transfers_for_lane_changes().unwrap();
        assert!(
            graph
                .prepare()
                .err()
                .unwrap()
                .to_string()
                .contains("has no bound operator")
        );
    }

    #[test]
    fn forward_reference_to_transfer_without_target_is_rejected() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Cpu),
            [],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sink, ExecutionLane::Cpu),
            [StageId(2)],
        );
        let transfer = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Transfer(TransferKind::DeviceToHost),
                ExecutionLane::Transfer,
            ),
            [source],
        );
        graph.set_root(sink).unwrap();
        assert!(matches!(
            graph.validate(),
            Err(ScheduleError::UnsupportedExecutionShape(message))
                if message == format!("p{} transfer requires an explicit target", transfer.index())
        ));
    }

    #[test]
    fn malformed_transfer_lane_and_target_is_rejected() {
        let mut graph = ExecutableGraph::new();
        let source = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Source, ExecutionLane::Cpu),
            [],
        );
        let transfer = graph.add_node(
            None,
            PhysicalNodeSpec::new(
                PhysicalNodeKind::Transfer(TransferKind::HostToDevice),
                ExecutionLane::Transfer,
            )
            .with_transfer_target(ExecutionLane::Cpu),
            [source],
        );
        let sink = graph.add_node(
            None,
            PhysicalNodeSpec::new(PhysicalNodeKind::Sink, ExecutionLane::Cpu),
            [transfer],
        );
        graph.set_root(sink).unwrap();
        assert!(graph.validate().is_err());
        assert_eq!(
            transfer_for_lanes(
                &ExecutionLane::Device {
                    class: DeviceClass::Metal,
                    ordinal: 0,
                },
                &ExecutionLane::Cpu,
            ),
            Some(TransferKind::DeviceToHost)
        );
        assert_eq!(
            transfer_for_lanes(
                &ExecutionLane::Device {
                    class: DeviceClass::Metal,
                    ordinal: 0,
                },
                &ExecutionLane::Device {
                    class: DeviceClass::Metal,
                    ordinal: 1,
                }
            ),
            Some(TransferKind::DeviceToDevice)
        );
    }
}
