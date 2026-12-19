//! Typed image dataflow. Only image sources, sampling, batching and
//! image transforms can occur in this graph.
pub use rivet_plan::*;
use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use thiserror::Error;
mod passes;
mod placement;
mod properties;
use super::{
    ImageConcat,
    op::{BatchConfig, ImageOp, IndexOp, SourceOp},
    planning::logical::{FusionGroupPayload, ImagePipelineContext},
};
pub(crate) use passes::*;
pub use placement::*;
pub use properties::*;

/// Globally unique mutation token, including across independently edited clones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PlanRevision(u64);

impl PlanRevision {
    fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(
            NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .expect("plan revision exhausted"),
        )
    }
}

/// Errors raised when validating or editing an image graph.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PlanError {
    #[error("logical plan has no root")]
    MissingRoot,
    #[error("node id {0} is outside the plan arena")]
    InvalidNodeId(usize),
    #[error("node {node} has invalid input node id {input}")]
    InvalidInput { node: usize, input: usize },
    #[error("logical plan contains a cycle through node {0}")]
    Cycle(usize),
    #[error("device cut node {0} must carry a rivet DeviceCut payload")]
    InvalidDeviceCutPayload(usize),
    #[error("device cut node {0} must have exactly one input")]
    InvalidDeviceCutArity(usize),
    #[error("device cut node {0} cannot target the CPU device class")]
    InvalidDeviceCutTarget(usize),
}

/// Small inline input list with capacity for two common edges and spillover
/// storage for future multi-input operators.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct NodeInputs {
    inline: [Option<NodeId>; 2],
    overflow: Vec<NodeId>,
    len: usize,
}

impl NodeInputs {
    pub fn new(inputs: impl IntoIterator<Item = NodeId>) -> Self {
        let mut out = Self::default();
        for input in inputs {
            if out.len < 2 {
                out.inline[out.len] = Some(input);
            } else {
                out.overflow.push(input);
            }
            out.len += 1;
        }
        out
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.inline
            .iter()
            .take(self.len.min(2))
            .flatten()
            .copied()
            .chain(self.overflow.iter().copied())
    }

    pub fn get(&self, index: usize) -> Option<NodeId> {
        if index >= self.len {
            None
        } else if index < 2 {
            self.inline[index]
        } else {
            self.overflow.get(index - 2).copied()
        }
    }

    fn replace_input(&mut self, index: usize, input: NodeId) -> bool {
        if index >= self.len {
            return false;
        }
        if index < 2 {
            self.inline[index] = Some(input);
        } else {
            self.overflow[index - 2] = input;
        }
        true
    }
}

impl fmt::Debug for NodeInputs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// A node in the logical graph.
#[derive(Clone)]
pub struct ImageNode {
    kind: NodeKind,
    inputs: NodeInputs,
    payload: Option<Arc<ImagePayload>>,
    semantic_identity: Option<u64>,
}

impl ImageNode {
    pub fn new(
        kind: NodeKind,
        inputs: impl IntoIterator<Item = NodeId>,
        payload: Option<Arc<ImagePayload>>,
    ) -> Self {
        Self {
            kind,
            inputs: NodeInputs::new(inputs),
            payload,
            semantic_identity: None,
        }
    }

    /// Stable semantic operator identity, independent of arena position.
    pub fn semantic_identity(&self) -> Option<u64> {
        self.semantic_identity
    }

    pub fn with_semantic_identity(mut self, identity: u64) -> Self {
        self.semantic_identity = Some(identity);
        self
    }

    /// Rewire a node while preserving its payload and semantic metadata.
    pub fn with_inputs(mut self, inputs: impl IntoIterator<Item = NodeId>) -> Self {
        self.inputs = NodeInputs::new(inputs);
        self
    }

    pub(crate) fn same_definition(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.inputs == other.inputs
            && self.semantic_identity == other.semantic_identity
            && match (&self.payload, &other.payload) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }

    pub fn kind(&self) -> NodeKind {
        self.kind
    }

    pub fn inputs(&self) -> &NodeInputs {
        &self.inputs
    }

    pub fn payload(&self) -> Option<&Arc<ImagePayload>> {
        self.payload.as_ref()
    }

    pub fn payload_as<T: ImageField>(&self) -> Option<&T> {
        T::get(self.payload.as_deref()?)
    }
}

impl fmt::Debug for ImageNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("ImageNode");
        debug
            .field("kind", &self.kind)
            .field("inputs", &self.inputs);
        if let Some(payload) = &self.payload {
            debug.field(
                "payload",
                &format_args!("{}::{}", payload.domain(), payload.name()),
            );
        }
        debug.finish()
    }
}

/// Append-only arena for logical nodes; replacement preserves node IDs.
#[derive(Clone, Default)]
pub struct PlanArena {
    nodes: Vec<ImageNode>,
}

impl PlanArena {
    pub fn add(&mut self, node: ImageNode) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(node);
        id
    }

    pub fn replace(&mut self, id: NodeId, node: ImageNode) -> Result<(), PlanError> {
        let slot = self
            .nodes
            .get_mut(id.0)
            .ok_or(PlanError::InvalidNodeId(id.0))?;
        *slot = node;
        Ok(())
    }

    pub fn get(&self, id: NodeId) -> Result<&ImageNode, PlanError> {
        self.nodes.get(id.0).ok_or(PlanError::InvalidNodeId(id.0))
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (NodeId, &ImageNode)> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(i, node)| (NodeId(i), node))
    }
}

/// Image dataflow with stable node IDs between compactions.
#[derive(Clone, Default)]
pub struct ImageGraph {
    root: Option<NodeId>,
    arena: PlanArena,
    context: Option<Arc<ImagePipelineContext>>,
    revision: PlanRevision,
    node_id_revision: PlanRevision,
}

impl ImageGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn revision(&self) -> PlanRevision {
        self.revision
    }

    pub fn add_node(&mut self, node: ImageNode) -> NodeId {
        self.revision = PlanRevision::fresh();
        self.arena.add(node)
    }

    pub fn replace_node(&mut self, id: NodeId, node: ImageNode) -> Result<(), PlanError> {
        if self.arena.get(id)?.same_definition(&node) {
            return Ok(());
        }
        self.arena.replace(id, node)?;
        self.revision = PlanRevision::fresh();
        Ok(())
    }

    /// Replace all edges to `old` with `new` and update the root if necessary.
    pub fn redirect_uses(&mut self, old: NodeId, new: NodeId) -> Result<(), PlanError> {
        self.arena.get(old)?;
        self.arena.get(new)?;
        let mut changed = false;
        for node in &mut self.arena.nodes {
            let positions = node
                .inputs
                .iter()
                .enumerate()
                .filter_map(|(index, input)| (input == old).then_some(index))
                .collect::<Vec<_>>();
            for index in positions {
                changed |= old != new;
                node.inputs.replace_input(index, new);
            }
        }
        if self.root == Some(old) {
            changed |= old != new;
            self.root = Some(new);
        }
        if changed {
            self.revision = PlanRevision::fresh();
        }
        Ok(())
    }

    /// Compact the arena to root-reachable nodes and return the old-to-new ID map.
    /// Callers must discard node annotations after compaction because IDs change.
    pub fn prune_unreachable(&mut self) -> Result<Vec<Option<NodeId>>, PlanError> {
        let preorder = self.preorder()?;
        let mut is_reachable = vec![false; self.arena.len()];
        for id in preorder {
            is_reachable[id.index()] = true;
        }
        // Keep existing arena order for surviving nodes. This makes ordinary
        // pipelines retain stable IDs while removing dead branches.
        let reachable = (0..self.arena.len())
            .filter(|index| is_reachable[*index])
            .map(NodeId)
            .collect::<Vec<_>>();
        let mut remap = vec![None; self.arena.len()];
        for (new, old) in reachable.iter().enumerate() {
            remap[old.index()] = Some(NodeId(new));
        }
        if reachable.len() == self.arena.len() {
            return Ok(remap);
        }
        self.revision = PlanRevision::fresh();
        self.node_id_revision = self.revision;
        let old_nodes = std::mem::take(&mut self.arena.nodes);
        self.arena.nodes = reachable
            .iter()
            .map(|old| {
                let node = &old_nodes[old.index()];
                let inputs = node
                    .inputs
                    .iter()
                    .map(|id| remap[id.index()].expect("reachable input"));
                node.clone().with_inputs(inputs)
            })
            .collect();
        self.root = self
            .root
            .map(|id| remap[id.index()].expect("root is reachable"));
        Ok(remap)
    }

    /// Validate and canonicalize the arena by dropping unreachable nodes while
    /// preserving insertion order and therefore stable IDs for live nodes.
    pub fn canonicalize(&mut self) -> Result<Vec<Option<NodeId>>, PlanError> {
        self.validate()?;
        self.prune_unreachable()
    }

    pub fn node(&self, id: NodeId) -> Result<&ImageNode, PlanError> {
        self.arena.get(id)
    }

    pub fn nodes(&self) -> impl ExactSizeIterator<Item = (NodeId, &ImageNode)> {
        self.arena.iter()
    }

    pub fn set_root(&mut self, root: NodeId) -> Result<(), PlanError> {
        self.arena.get(root)?;
        if self.root != Some(root) {
            self.root = Some(root);
            self.revision = PlanRevision::fresh();
        }
        Ok(())
    }

    pub fn root(&self) -> Result<NodeId, PlanError> {
        self.root.ok_or(PlanError::MissingRoot)
    }

    pub(crate) fn set_context(&mut self, context: Arc<ImagePipelineContext>) {
        if self
            .context
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, &context))
        {
            self.context = Some(context);
            self.revision = PlanRevision::fresh();
        }
    }

    pub(crate) fn context(&self) -> Option<&ImagePipelineContext> {
        self.context.as_deref()
    }

    /// Direct input dependencies of this node, in declared input order.
    pub fn parents(&self, id: NodeId) -> Result<Vec<NodeId>, PlanError> {
        Ok(self.arena.get(id)?.inputs.iter().collect())
    }

    /// Direct consumers of this node, in arena insertion order.
    pub fn children(&self, id: NodeId) -> Result<Vec<NodeId>, PlanError> {
        self.arena.get(id)?;
        Ok(self
            .arena
            .iter()
            .filter_map(|(child, node)| {
                node.inputs.iter().any(|input| input == id).then_some(child)
            })
            .collect())
    }

    /// Deterministic depth-first preorder, following ordered input edges.
    pub fn preorder(&self) -> Result<Vec<NodeId>, PlanError> {
        let root = self.root()?;
        let mut stack = vec![root];
        let mut seen = vec![false; self.arena.len()];
        let mut out = Vec::new();
        while let Some(id) = stack.pop() {
            let node = self.arena.get(id)?;
            if seen[id.0] {
                continue;
            }
            seen[id.0] = true;
            out.push(id);
            for child in node.inputs.iter().collect::<Vec<_>>().into_iter().rev() {
                stack.push(child);
            }
        }
        Ok(out)
    }

    /// Root-reachable nodes in dependency order. Shared inputs appear once.
    /// Reversing preorder is insufficient for graphs with shared dependencies.
    pub fn topological_order(&self) -> Result<Vec<NodeId>, PlanError> {
        self.validate()?;
        fn visit(
            plan: &ImageGraph,
            id: NodeId,
            seen: &mut [bool],
            out: &mut Vec<NodeId>,
        ) -> Result<(), PlanError> {
            if seen[id.index()] {
                return Ok(());
            }
            seen[id.index()] = true;
            for input in plan.node(id)?.inputs().iter() {
                visit(plan, input, seen, out)?;
            }
            out.push(id);
            Ok(())
        }
        let mut out = Vec::new();
        visit(
            self,
            self.root()?,
            &mut vec![false; self.arena.len()],
            &mut out,
        )?;
        Ok(out)
    }

    pub fn validate(&self) -> Result<(), PlanError> {
        let root = self.root()?;
        self.arena.get(root)?;
        for (node_id, node) in self.arena.iter() {
            if node.kind == NodeKind::DeviceCut {
                if node.inputs.len() != 1 {
                    return Err(PlanError::InvalidDeviceCutArity(node_id.index()));
                }
                let Some(cut) = node.payload_as::<DeviceCut>() else {
                    return Err(PlanError::InvalidDeviceCutPayload(node_id.index()));
                };
                if cut.target.class == DeviceClass::Cpu {
                    return Err(PlanError::InvalidDeviceCutTarget(node_id.index()));
                }
            }
            for input in node.inputs.iter() {
                if input.0 >= self.arena.len() {
                    return Err(PlanError::InvalidInput {
                        node: node_id.0,
                        input: input.0,
                    });
                }
            }
        }
        let mut state = vec![0u8; self.arena.len()];
        fn visit(id: NodeId, arena: &PlanArena, state: &mut [u8]) -> Result<(), PlanError> {
            match state[id.0] {
                1 => return Err(PlanError::Cycle(id.0)),
                2 => return Ok(()),
                _ => {}
            }
            state[id.0] = 1;
            for input in arena.get(id)?.inputs.iter() {
                visit(input, arena, state)?;
            }
            state[id.0] = 2;
            Ok(())
        }
        visit(root, &self.arena, &mut state)?;
        for (id, _) in self.arena.iter() {
            visit(id, &self.arena, &mut state)?;
        }
        Ok(())
    }

    pub fn explain(&self) -> Result<String, PlanError> {
        self.validate()?;
        let root = self.root()?;
        let mut out = format!("ImageGraph(root=%{})\n", root.0);
        for (id, node) in self.arena.iter() {
            let label = if let Some(cut) = node.payload_as::<DeviceCut>() {
                match &cut.target.class {
                    DeviceClass::Metal => {
                        format!(" rivet::{}({})", "DeviceCutToMetal", cut.target.ordinal)
                    }
                    class => format!(
                        " rivet::DeviceCut({class:?}, ordinal={})",
                        cut.target.ordinal
                    ),
                }
            } else {
                node.payload
                    .as_ref()
                    .map(|p| format!(" {}::{}", p.domain(), p.name()))
                    .unwrap_or_default()
            };
            let inputs = node
                .inputs
                .iter()
                .map(|id| format!("%{}", id.0))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(
                "  %{} {:?}{} <- [{}]\n",
                id.0, node.kind, label, inputs
            ));
        }
        Ok(out)
    }

    /// Infer and validate value properties in input-before-consumer order.
    pub fn infer_properties(
        &self,
        inference: &dyn PropertyInference,
    ) -> Result<PropertyAnnotations, InferenceError> {
        self.validate().map_err(InferenceError::InvalidPlan)?;
        let mut annotations = PropertyAnnotations::default();
        let mut active = vec![false; self.arena.len()];
        fn infer_node(
            plan: &ImageGraph,
            id: NodeId,
            inference: &dyn PropertyInference,
            annotations: &mut PropertyAnnotations,
            active: &mut [bool],
        ) -> Result<(), InferenceError> {
            if annotations.values.contains_key(&id) {
                return Ok(());
            }
            if active[id.index()] {
                return Err(InferenceError::Cycle(id));
            }
            active[id.index()] = true;
            let node = plan.node(id).map_err(InferenceError::InvalidPlan)?;
            let mut inputs = Vec::with_capacity(node.inputs().len());
            for input in node.inputs().iter() {
                infer_node(plan, input, inference, annotations, active)?;
                inputs.push(annotations.values[&input].clone());
            }
            let properties = inference
                .infer_node(node, &inputs)
                .map_err(|message| InferenceError::Node { node: id, message })?;
            annotations.values.insert(id, properties);
            active[id.index()] = false;
            Ok(())
        }
        infer_node(
            self,
            self.root().map_err(InferenceError::InvalidPlan)?,
            inference,
            &mut annotations,
            &mut active,
        )?;
        annotations.revision = Some(self.revision());
        annotations.node_id_revision = Some(self.node_id_revision);
        Ok(annotations)
    }
}

/// Typed access to one variant of an image node.
pub trait ImageField: Sized {
    fn get(payload: &ImagePayload) -> Option<&Self>;
}

macro_rules! image_payloads {
    ($($variant:ident($ty:ty)),+ $(,)?) => {
        pub enum ImagePayload {
            $($variant($ty)),+
        }

        $(
            impl From<$ty> for ImagePayload {
                fn from(value: $ty) -> Self {
                    Self::$variant(value)
                }
            }

            impl ImageField for $ty {
                fn get(payload: &ImagePayload) -> Option<&Self> {
                    match payload {
                        ImagePayload::$variant(value) => Some(value),
                        _ => None,
                    }
                }
            }
        )+
    };
}

image_payloads!(
    Source(SourceOp),
    Index(IndexOp),
    Batch(BatchConfig),
    Transform(ImageOp),
    Concat(ImageConcat),
    Fused(FusionGroupPayload),
    Device(DeviceCut),
);

impl ImagePayload {
    pub fn shared(value: impl Into<Self>) -> Arc<Self> {
        Arc::new(value.into())
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Source(_) => "Source",
            Self::Index(_) => "IndexOp",
            Self::Batch(_) => "BatchConfig",
            Self::Transform(op) => op.name(),
            Self::Concat(_) => "ImageConcat",
            Self::Fused(_) => "FusionGroup",
            Self::Device(cut) if cut.target.class == DeviceClass::Metal => "DeviceCutToMetal",
            Self::Device(_) => "DeviceCut",
        }
    }

    pub fn domain(&self) -> &'static str {
        if matches!(self, Self::Device(_)) {
            "rivet"
        } else {
            "vision"
        }
    }
    pub(crate) fn as_domain_op(&self) -> Option<&dyn DomainOp> {
        match self {
            Self::Transform(op) => Some(op),
            Self::Concat(join) => Some(join),
            _ => None,
        }
    }
}
pub(crate) trait DomainOp {
    fn infer_properties(&self, inputs: &[ValueProperties]) -> Result<ValueProperties, String>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::graph::{ImageNode, ImageOp, ImagePayload};
    #[test]
    fn explain_and_traversal_are_stable() {
        let mut plan = ImageGraph::new();
        let source = plan.add_node(ImageNode::new(NodeKind::Source, [], None));
        let op = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [source],
            Some(ImagePayload::shared(ImageOp::invert())),
        ));
        let sink = plan.add_node(ImageNode::new(NodeKind::Sink, [op], None));
        plan.set_root(sink).unwrap();
        assert_eq!(plan.preorder().unwrap(), [sink, op, source]);
        assert_eq!(plan.parents(op).unwrap(), [source]);
        assert_eq!(plan.children(op).unwrap(), [sink]);
        assert_eq!(
            plan.explain().unwrap(),
            "ImageGraph(root=%2)\n  %0 Source <- []\n  %1 Op vision::Invert <- [%0]\n  %2 Sink <- [%1]\n"
        );
    }

    #[test]
    fn semantic_identity_survives_rewiring_and_arena_compaction() {
        let mut plan = ImageGraph::new();
        plan.add_node(ImageNode::new(NodeKind::Source, [], None));
        let source = plan.add_node(ImageNode::new(NodeKind::Source, [], None));
        let op =
            plan.add_node(ImageNode::new(NodeKind::Op, [source], None).with_semantic_identity(73));
        let sink = plan.add_node(ImageNode::new(NodeKind::Sink, [op], None));
        plan.set_root(sink).unwrap();
        let rewired = plan.node(op).unwrap().clone().with_inputs([source]);
        assert_eq!(rewired.semantic_identity(), Some(73));
        plan.replace_node(op, rewired).unwrap();
        let remap = plan.prune_unreachable().unwrap();
        assert_eq!(
            plan.node(remap[op.index()].unwrap())
                .unwrap()
                .semantic_identity(),
            Some(73)
        );
        assert_ne!(remap[op.index()].unwrap(), op);
    }

    #[test]
    fn device_cut_is_plain_target_data_and_participates_in_plan_traversal() {
        let mut plan = ImageGraph::new();
        let source = plan.add_node(ImageNode::new(NodeKind::Source, [], None));
        let metal_cut = plan.add_node(ImageNode::new(
            NodeKind::DeviceCut,
            [source],
            Some(ImagePayload::shared(DeviceCut::new(DeviceTarget::metal(3)))),
        ));
        let sink = plan.add_node(ImageNode::new(NodeKind::Sink, [metal_cut], None));
        plan.set_root(sink).unwrap();

        let traversal = plan.preorder().unwrap();
        assert_eq!(traversal, [sink, metal_cut, source]);
        assert_eq!(plan.clone().preorder().unwrap(), traversal);
        assert_eq!(plan.parents(metal_cut).unwrap(), [source]);
        assert_eq!(plan.children(metal_cut).unwrap(), [sink]);
        let explanation = plan.explain().unwrap();
        assert!(explanation.contains("DeviceCutToMetal(3)"), "{explanation}");

        let metal = plan
            .node(metal_cut)
            .unwrap()
            .payload_as::<DeviceCut>()
            .unwrap();
        assert_eq!(metal.target, DeviceTarget::metal(3));
        assert_eq!(metal.target.class, DeviceClass::Metal);
        assert_eq!(metal.target.ordinal, 3);

        let metal = DeviceCut::new(DeviceTarget::metal(1));
        assert_eq!(ImagePayload::from(metal.clone()).name(), "DeviceCutToMetal");
        assert_eq!(metal.target.class, DeviceClass::Metal);
    }

    #[test]
    fn device_cut_validation_rejects_missing_payload_bad_arity_and_cpu_target() {
        let mut missing_payload = ImageGraph::new();
        let source = missing_payload.add_node(ImageNode::new(NodeKind::Source, [], None));
        let cut = missing_payload.add_node(ImageNode::new(NodeKind::DeviceCut, [source], None));
        let sink = missing_payload.add_node(ImageNode::new(NodeKind::Sink, [cut], None));
        missing_payload.set_root(sink).unwrap();
        assert_eq!(
            missing_payload.validate(),
            Err(PlanError::InvalidDeviceCutPayload(cut.index()))
        );

        let mut bad_arity = ImageGraph::new();
        let source = bad_arity.add_node(ImageNode::new(NodeKind::Source, [], None));
        let cut = bad_arity.add_node(ImageNode::new(
            NodeKind::DeviceCut,
            [source, source],
            Some(ImagePayload::shared(DeviceCut::new(DeviceTarget::metal(0)))),
        ));
        let sink = bad_arity.add_node(ImageNode::new(NodeKind::Sink, [cut], None));
        bad_arity.set_root(sink).unwrap();
        assert_eq!(
            bad_arity.validate(),
            Err(PlanError::InvalidDeviceCutArity(cut.index()))
        );

        let mut cpu_target = ImageGraph::new();
        let source = cpu_target.add_node(ImageNode::new(NodeKind::Source, [], None));
        let cut = cpu_target.add_node(ImageNode::new(
            NodeKind::DeviceCut,
            [source],
            Some(ImagePayload::shared(DeviceCut::new(DeviceTarget::new(
                DeviceClass::Cpu,
                0,
            )))),
        ));
        let sink = cpu_target.add_node(ImageNode::new(NodeKind::Sink, [cut], None));
        cpu_target.set_root(sink).unwrap();
        assert_eq!(
            cpu_target.validate(),
            Err(PlanError::InvalidDeviceCutTarget(cut.index()))
        );
    }

    #[test]
    fn replacement_keeps_id_and_validation_rejects_cycle() {
        let mut plan = ImageGraph::new();
        let source = plan.add_node(ImageNode::new(NodeKind::Source, [], None));
        plan.set_root(source).unwrap();
        plan.replace_node(source, ImageNode::new(NodeKind::Op, [source], None))
            .unwrap();
        assert_eq!(plan.validate(), Err(PlanError::Cycle(source.index())));
    }

    #[test]
    fn canonicalization_drops_unreachable_nodes_and_keeps_live_arena_order() {
        let mut plan = ImageGraph::new();
        let source = plan.add_node(ImageNode::new(NodeKind::Source, [], None));
        let _dead = plan.add_node(ImageNode::new(NodeKind::Source, [], None));
        let op = plan.add_node(ImageNode::new(
            NodeKind::Op,
            [source],
            Some(ImagePayload::shared(ImageOp::invert())),
        ));
        let sink = plan.add_node(ImageNode::new(NodeKind::Sink, [op], None));
        plan.set_root(sink).unwrap();

        let mapping = plan.canonicalize().unwrap();
        assert_eq!(
            mapping,
            [Some(NodeId(0)), None, Some(NodeId(1)), Some(NodeId(2))]
        );
        assert_eq!(plan.root().unwrap(), NodeId(2));
        assert_eq!(plan.preorder().unwrap(), [NodeId(2), NodeId(1), NodeId(0)]);
        assert_eq!(
            plan.node(NodeId(1)).unwrap().inputs().get(0),
            Some(NodeId(0))
        );
        assert_eq!(plan.arena.len(), 3);
        assert!(plan.validate().is_ok());
    }
}
