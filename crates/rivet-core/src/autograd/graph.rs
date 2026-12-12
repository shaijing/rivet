//! Immutable reverse edges with optional hooks, tracing and retained gradients.
use super::mode::Layer;
use crate::{Layout, Shape, Storage, Tensor, TensorId};
use std::fmt;
use std::sync::{Arc, Mutex};

pub(crate) struct Node {
    pub(crate) id: TensorId,
    pub(crate) kind: NodeKind,
    pub(crate) extras: std::sync::OnceLock<Box<super::debug::Extras>>,
    // Follow transformed values even when a callback sends them to a worker.
    pub(crate) layer: Layer,
    // The same value seen from the enclosing transform. Only nested calls
    // build a projection. It never points back to its inner counterpart.
    pub(crate) outer: Option<Arc<Node>>,
}

type Edge = Option<Arc<Node>>;

/// Preserve input positions, including constants and repeated parents.
/// Fixed arities avoid a separate allocation on the ordinary recording path.
pub(crate) enum Inputs {
    One([Edge; 1]),
    Two([Edge; 2]),
    Many(Box<[Edge]>),
}

impl Inputs {
    #[inline]
    pub(crate) fn new(mut edges: impl ExactSizeIterator<Item = Edge>) -> Self {
        let len = edges.len();
        let mut next = || edges.next().expect("known input count");
        match len {
            1 => Self::One([next()]),
            2 => Self::Two([next(), next()]),
            _ => Self::Many(edges.collect()),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [Edge] {
        match self {
            Self::One(v) => v,
            Self::Two(v) => v,
            Self::Many(v) => v,
        }
    }
}

impl std::ops::Deref for Inputs {
    type Target = [Edge];

    #[inline]
    fn deref(&self) -> &[Edge] {
        match self {
            Self::One(v) => v,
            Self::Two(v) => v,
            Self::Many(v) => v,
        }
    }
}

impl<'a> IntoIterator for &'a Inputs {
    type Item = &'a Edge;
    type IntoIter = std::slice::Iter<'a, Edge>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub(crate) enum NodeKind {
    Leaf {
        // Function transforms can use a temporary leaf with no persistent slot.
        slot: Option<Mutex<Option<Tensor>>>,
    },
    Op {
        inputs: Inputs,
        rule: VjpRule,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ProductOp {
    Dot,
    Matmul,
}

impl ProductOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Dot => "dot",
            Self::Matmul => "matmul",
        }
    }
}

#[derive(Clone)]
pub(crate) enum VjpRule {
    Compiled(super::ir::CompiledRule),
    Mixed(super::precision::MixedRule),
    Checkpoint(super::checkpoint::CheckpointRule),
    Custom(super::custom::CustomRule),
    // Output metadata is needed only for a forward sweep, e.g. to push
    // a tangent through reshape. Share it between projected layers.
    Linearized(Arc<(VjpRule, Shape, crate::DType)>),
    Extreme(super::ExtremeRule),
    Ordering(super::OrderingRule),
    Vector(super::VectorRule),
    Statistics(super::StatisticsRule),
    Mask(super::MaskRule),
    Padding(super::PaddingRule),
    Advanced(super::AdvancedRule),
    Affine(super::AffineRule),
    Dense(super::rules::DenseRule),
    Structured(super::StructuredRule),
    Grid(super::GridRule),
    Interpolation(super::InterpolationRule),
    Unary(super::UnaryRule),
    Scale(f64),
    Spectral(super::SpectralRule),
    Spatial(super::SpatialRule),
    Activation(super::ActivationRule),
    Index(super::IndexRule),
    Norm(super::NormRule),
    Arithmetic(super::ArithmeticRule),
    Shape(super::ShapeRule),
    Product {
        lhs: Option<Arc<SavedTensor>>,
        rhs: Option<Arc<SavedTensor>>,
        op: ProductOp,
    },
    Add,
    Direct(super::TapeFragment),
}

/// A value saved for backward cannot hold its own history, even when the value
/// is an operation's output. Keep the layout to interpret non-contiguous views.
pub(crate) struct SavedTensor {
    pub(crate) storage: Arc<Storage>,
    pub(crate) layout: SavedLayout,
}

/// Only an operand already known to have no history can be borrowed.
/// Output snapshots always own their layout, since recording attaches
/// history to the result after creating the rule.
pub(crate) enum SavedLayout {
    Owned(Layout),
    Constant(Tensor),
    SameAs(Arc<SavedTensor>),
}

impl std::ops::Deref for SavedLayout {
    type Target = Layout;

    fn deref(&self) -> &Layout {
        match self {
            Self::Owned(layout) => layout,
            Self::Constant(value) => value.layout(),
            Self::SameAs(other) => &other.layout,
        }
    }
}

impl fmt::Debug for SavedTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SavedTensor")
            .field("dtype", &self.storage.dtype())
            .field("shape", &self.layout.shape())
            .finish()
    }
}

impl fmt::Debug for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut summary = f.debug_struct("Node");
        summary.field("id", &self.id);
        match &self.kind {
            NodeKind::Leaf { .. } => summary.field("op", &"leaf"),
            NodeKind::Op { rule, .. } => match rule {
                VjpRule::Linearized(trace) => summary.field("linearized", &trace.1),
                VjpRule::Compiled(_) => summary.field("op", &"jit"),
                VjpRule::Mixed(rule) => summary.field("mixed", rule),
                VjpRule::Checkpoint(_) => summary.field("op", &"checkpoint"),
                VjpRule::Custom(rule) => summary.field("op", &rule.op_name()),
                VjpRule::Spectral(rule) => summary.field("spectral", rule),
                VjpRule::Spatial(rule) => summary.field("spatial", rule),
                VjpRule::Extreme(rule) => summary.field("extreme", rule),
                VjpRule::Ordering(rule) => summary.field("ordering", rule),
                VjpRule::Vector(rule) => summary.field("vector", rule),
                VjpRule::Statistics(rule) => summary.field("statistics", rule),
                VjpRule::Mask(rule) => summary.field("mask", rule),
                VjpRule::Padding(rule) => summary.field("padding", rule),
                VjpRule::Advanced(rule) => summary.field("advanced", rule),
                VjpRule::Affine(rule) => summary.field("affine", rule),
                VjpRule::Dense(rule) => summary.field("dense", rule),
                VjpRule::Structured(rule) => summary.field("structured", rule),
                VjpRule::Grid(rule) => summary.field("grid", rule),
                VjpRule::Interpolation(rule) => summary.field("interpolation", rule),
                VjpRule::Unary(rule) => summary.field("unary", rule),
                VjpRule::Scale(mul) => summary.field("scale", mul),
                VjpRule::Activation(rule) => summary.field("activation", rule),
                VjpRule::Index(rule) => summary.field("indexing", rule),
                VjpRule::Norm(rule) => summary.field("normalization", rule),
                VjpRule::Arithmetic(rule) => summary.field("arithmetic", rule),
                VjpRule::Shape(rule) => summary.field("shape", rule),
                VjpRule::Add => summary.field("op", &"add"),
                VjpRule::Product { op, lhs, rhs } => summary
                    .field("op", &op.name())
                    .field("lhs", lhs)
                    .field("rhs", rhs),
                VjpRule::Direct(tape) => summary.field("op", &tape.inspection().0),
            },
        };
        summary.finish()
    }
}

impl Node {
    pub(crate) fn new(id: TensorId, kind: NodeKind) -> Self {
        let layer = match &kind {
            NodeKind::Leaf { .. } => Layer::default(),
            NodeKind::Op { inputs, .. } => inputs
                .iter()
                .flatten()
                .max_by_key(|p| p.layer.depth)
                .map(|p| p.layer.clone())
                .unwrap_or_default(),
        };
        Self::in_layer(id, kind, layer)
    }

    // Recording already validated all input layers. In the ordinary
    // non-nested case there is no need to read the input edges again.
    #[inline]
    pub(crate) fn in_layer(id: TensorId, kind: NodeKind, layer: Layer) -> Self {
        let outer = if layer.parent.is_eager() {
            None
        } else {
            Self::projection(&kind, &layer.outer)
        };
        Self {
            id,
            extras: Default::default(),
            kind,
            layer,
            outer,
        }
    }

    fn projection(kind: &NodeKind, outer: &Layer) -> Option<Arc<Self>> {
        let NodeKind::Op { inputs, rule } = kind else {
            return None;
        };
        // All inner edges terminate at temporary leaves. For the outer
        // graph, substitute their original histories and preserve captures.
        let parents = Inputs::new(inputs.iter().map(|p| Self::project(p, outer)));
        // A capture can skip levels. Never synthesize dependencies on
        // intervening transforms that do not own any of these operands.
        parents
            .iter()
            .flatten()
            .any(|p| !p.layer.id.is_eager())
            .then(|| {
                Arc::new(Self::new(
                    TensorId::new(),
                    NodeKind::Op {
                        inputs: parents,
                        rule: rule.clone(),
                    },
                ))
            })
    }

    pub(crate) fn project(edge: &Edge, target: &Layer) -> Edge {
        if target.id.is_eager() {
            return None;
        }
        let mut node = edge.as_ref()?;
        while node.layer.depth > target.depth {
            node = node.outer.as_ref()?;
        }
        (!node.layer.id.is_eager() && target.contains(&node.layer)).then(|| node.clone())
    }

    fn take_parents(&mut self, pending: &mut Vec<Arc<Node>>) {
        if let Some(node) = self.outer.take() {
            pending.push(node);
        }
        if let NodeKind::Op { inputs, .. } = &mut self.kind {
            for edge in inputs.as_mut_slice().iter_mut().filter_map(Option::take) {
                pending.push(edge);
            }
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        // Never recurse through strong edges. Arc::into_inner consumes one
        // edge and gives the last owner the node, including concurrent drops.
        let mut pending = Vec::new();
        self.take_parents(&mut pending);
        while let Some(edge) = pending.pop() {
            if let Some(mut node) = Arc::into_inner(edge) {
                node.take_parents(&mut pending);
            }
        }
    }
}

impl VjpRule {
    pub(super) fn compiled(&self) -> Option<&super::ir::CompiledRule> {
        match self {
            Self::Compiled(r) => Some(r),
            Self::Linearized(t) => t.0.compiled(),
            _ => None,
        }
    }

    pub(super) fn custom(&self) -> Option<&super::custom::CustomRule> {
        match self {
            Self::Custom(rule) => Some(rule),
            Self::Linearized(trace) => trace.0.custom(),
            _ => None,
        }
    }
}
