//! Immutable reverse edges. Only a persistent leaf has a writable gradient slot.
use crate::{Layout, Shape, Storage, Tensor, TensorId};
use std::fmt;
use std::sync::{Arc, Mutex};

pub(crate) struct Node {
    pub(crate) id: TensorId,
    pub(crate) kind: NodeKind,
    // Follow transformed values even when a callback sends them to a worker.
    pub(crate) has_temporary: bool,
}

pub(crate) enum NodeKind {
    Leaf {
        // Function transforms can use a temporary leaf with no persistent slot.
        slot: Option<Mutex<Option<Tensor>>>,
    },
    Op {
        // Preserve input positions including constant operands and repeated parents.
        inputs: Box<[Option<Arc<Node>>]>,
        rule: VjpRule,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ProductOp {
    Mul,
    Dot,
    Matmul,
}

impl ProductOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Mul => "mul",
            Self::Dot => "dot",
            Self::Matmul => "matmul",
        }
    }
}

pub(crate) enum VjpRule {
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
    SumAll {
        input: Shape,
    },
}

/// A value saved for backward cannot hold its own history, even when the value
/// is an operation's output. Keep the layout to interpret non-contiguous views.
pub(crate) struct SavedTensor {
    pub(crate) storage: Arc<Storage>,
    pub(crate) layout: Layout,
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
                VjpRule::SumAll { input } => summary.field("op", &"sum_all").field("input", input),
            },
        };
        summary.finish()
    }
}

impl Node {
    pub(crate) fn new(id: TensorId, kind: NodeKind) -> Self {
        let has_temporary = match &kind {
            NodeKind::Leaf { slot } => slot.is_none(),
            NodeKind::Op { inputs, .. } => inputs.iter().flatten().any(|n| n.has_temporary),
        };
        Self {
            id,
            kind,
            has_temporary,
        }
    }

    fn take_parents(&mut self, pending: &mut Vec<Arc<Node>>) {
        if let NodeKind::Op { inputs, .. } = &mut self.kind {
            for edge in inputs.iter_mut().filter_map(Option::take) {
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
