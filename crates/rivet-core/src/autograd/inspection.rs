//! Immutable graph descriptions assembled on demand. No tensor handles,
//! storage references, hooks, or gradient slots escape the traversal.
use super::{
    ActivationRule, AffineRule, ArithmeticRule, ExtremeRule, IndexRule, InterpolationRule,
    MaskRule, NormRule, PaddingRule, ShapeRule, VectorRule,
    graph::{Node, NodeKind, SavedTensor, VjpRule},
};
use std::sync::Arc;

// Charge a retained allocation once per node, including when both inputs
// alias the same storage. A small view can pin a much larger allocation.
pub(super) fn saved_bytes<const N: usize>(saved: [Option<&SavedTensor>; N]) -> usize {
    let mut total = 0usize;
    for (i, item) in saved.iter().enumerate() {
        let Some(t) = item else { continue };
        if !saved[..i]
            .iter()
            .flatten()
            .any(|other| Arc::ptr_eq(&other.storage, &t.storage))
        {
            total = total.saturating_add(
                t.storage
                    .len()
                    .saturating_mul(t.storage.dtype().size_in_bytes()),
            );
        }
    }
    total
}

impl Node {
    pub(super) fn op_name(&self) -> &'static str {
        match &self.kind {
            NodeKind::Leaf { .. } => "leaf",
            NodeKind::Op { rule, .. } => describe(rule).0,
        }
    }
    pub(super) fn snapshot_bytes(&self) -> usize {
        match &self.kind {
            NodeKind::Leaf { .. } => 0,
            NodeKind::Op { rule, .. } => describe(rule).1,
        }
    }
}

// Names designate recorded primitives. Several public wrappers deliberately
// lower to the same rule, such as get and narrow lowering to a slice.
fn describe(rule: &VjpRule) -> (&'static str, usize) {
    use VjpRule::*;
    match rule {
        Linearized(trace) => describe(&trace.0),
        Compiled(rule) => ("jit", rule.bytes()),
        Mixed(rule) => rule.inspection(),
        Checkpoint(rule) => ("checkpoint", rule.snapshot_bytes()),
        Custom(rule) => (rule.op_name(), rule.snapshot_bytes()),
        Add => ("add", 0),
        Direct(tape) => tape.inspection(),
        Scale(_) => ("affine", 0),
        Product { lhs, rhs, op } => (op.name(), saved_bytes([lhs.as_deref(), rhs.as_deref()])),
        Grid(r) => r.inspection(),
        Advanced(r) => r.inspection(),
        Statistics(r) => r.inspection(),
        Dense(r) => r.inspection(),
        Structured(r) => r.inspection(),
        Spatial(r) => r.inspection(),
        Spectral(r) => r.inspection(),
        Unary(r) => r.inspection(),
        Ordering(r) => r.inspection(),
        Extreme(r) => match r {
            ExtremeRule::Reduce(group) => group.inspection(),
            ExtremeRule::Pair { left, right } => (
                if right.is_some() {
                    "pair_extreme"
                } else {
                    "clamp"
                },
                saved_bytes([Some(left), right.as_deref()]),
            ),
        },
        Activation(r) => match r {
            ActivationRule::Where(m) => ("where_cond", saved_bytes([Some(m)])),
            ActivationRule::Exp(y) => ("exp", saved_bytes([Some(y)])),
            ActivationRule::Log(x) => ("log", saved_bytes([Some(x)])),
            ActivationRule::Relu(y) => ("relu", saved_bytes([Some(y)])),
            ActivationRule::LogSumExp { input, .. } => ("log_sum_exp", saved_bytes([Some(input)])),
            ActivationRule::LogSoftmax { output, .. } => {
                ("log_softmax", saved_bytes([Some(output)]))
            }
            ActivationRule::MaskedSoftmax { output, mask, .. } => {
                ("masked_softmax", saved_bytes([Some(output), Some(mask)]))
            }
            ActivationRule::Softmax { output, .. } => ("softmax", saved_bytes([Some(output)])),
            ActivationRule::ScaledSoftmax { input, seed, .. } => {
                ("softmax", saved_bytes([Some(input), seed.as_deref()]))
            }
        },
        Arithmetic(r) => match r {
            ArithmeticRule::Neg => ("neg", 0),
            ArithmeticRule::Sub => ("sub", 0),
            ArithmeticRule::Polar { angle, lhs, rhs } => (
                if *angle { "atan2" } else { "hypot" },
                saved_bytes([Some(lhs), Some(rhs)]),
            ),
            ArithmeticRule::Div {
                numerator,
                denominator,
            } => (
                "div",
                saved_bytes([numerator.as_deref(), Some(denominator)]),
            ),
            ArithmeticRule::Power { base, exponent } => (
                if exponent.storage.dtype().is_int() {
                    "powi"
                } else {
                    "pow"
                },
                saved_bytes([Some(base), Some(exponent)]),
            ),
            ArithmeticRule::Weighted(w) => w.inspection(),
        },
        Shape(r) => match r {
            ShapeRule::Reshape(_) => ("reshape", 0),
            ShapeRule::Transpose(..) => ("transpose", 0),
            ShapeRule::Permute(_) => ("permute", 0),
            ShapeRule::Copy(_) => ("copy", 0),
            ShapeRule::Cumsum(_) => ("cumsum", 0),
            ShapeRule::Flip(_) => ("flip", 0),
            ShapeRule::Stack(_) => ("stack", 0),
            ShapeRule::EmptyProduct(_) => ("empty_product", 0),
            ShapeRule::Cat(..) => ("cat", 0),
            ShapeRule::Diag(_) => ("diag", 0),
            ShapeRule::Triangle(_, upper) => (if *upper { "triu" } else { "tril" }, 0),
            ShapeRule::Reduce(group) => group.inspection(),
        },
        Index(r) => match r {
            IndexRule::Read(_) => ("read_selection", 0),
            IndexRule::View(_) => ("slice", 0),
            IndexRule::Empty(_) => ("empty_selection", 0),
            IndexRule::Scatter {
                indexes, winners, ..
            } => ("scatter", saved_bytes([Some(indexes), winners.as_deref()])),
            IndexRule::Gather { indexes, .. } => ("gather", saved_bytes([Some(indexes)])),
            IndexRule::Windows { .. } => ("windows", 0),
            IndexRule::Unfold { .. } => ("unfold", 0),
        },
        Mask(r) => match r {
            MaskRule::Select { mask, .. } => ("mask_select", saved_bytes([Some(mask)])),
            MaskRule::Scatter(mask) => ("mask_scatter", saved_bytes([Some(mask)])),
            MaskRule::Reduce(group) => group.inspection(),
        },
        Norm(r) => match r {
            NormRule::Forward(f) => f.inspection(),
            NormRule::Cast(_) => ("cast", 0),
            NormRule::Inverse {
                normalized,
                inverse,
                rows,
                ..
            } => (
                "inverse_std",
                saved_bytes([Some(normalized), Some(inverse), rows.as_deref()]),
            ),
        },
        Vector(r) => match r {
            VectorRule::Norm { input, .. } => ("vector_norm", saved_bytes([Some(input)])),
            VectorRule::Normalize { input, .. } => ("normalize", saved_bytes([Some(input)])),
            VectorRule::Cosine { lhs, rhs, .. } => {
                ("cosine_similarity", saved_bytes([Some(lhs), Some(rhs)]))
            }
            VectorRule::Pullback { input, seed, .. } => (
                "vector_backward",
                saved_bytes([Some(input), seed.as_deref()]),
            ),
        },
        Affine(r) => match r {
            AffineRule::MatrixCopy { .. } => ("matrix_copy", 0),
            AffineRule::RankPair { factors, .. } => (
                "symmetric_rank_update",
                saved_bytes([factors[0].as_deref(), factors[1].as_deref()]),
            ),
            AffineRule::Product { lhs, rhs, .. } => (
                "affine_product",
                saved_bytes([lhs.as_deref(), rhs.as_deref()]),
            ),
            AffineRule::Gram { input, .. } => ("gram", saved_bytes([input.as_deref()])),
            AffineRule::Inactive { .. } => ("inactive_product", 0),
        },
        Interpolation(r) => match r {
            InterpolationRule::Resize { .. } => ("interpolate", 0),
            InterpolationRule::ResizeAdjoint { .. } => ("interpolate_backward", 0),
            InterpolationRule::Fold(_) => ("fold", 0),
            InterpolationRule::Columns(_) => ("unfold_columns", 0),
        },
        Padding(r) => match r {
            PaddingRule::Boundary { .. } => ("pad", 0),
            PaddingRule::Transpose { .. } => ("pad_backward", 0),
            PaddingRule::Batch { .. } => ("stack_padded", 0),
        },
    }
}

use super::{AutogradError, AutogradErrorKind};
use crate::{DType, Error, Result, Shape, Tensor, TensorId};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Read-only description of one recorded primitive. Inputs retain argument
/// positions and duplicate edges. None denotes a constant argument.
#[derive(Debug, Clone)]
pub struct GraphNode {
    pub id: TensorId,
    pub op: &'static str,
    pub inputs: Box<[Option<TensorId>]>,
    pub layer: u64,
    pub parent_layer: u64,
    pub outer: Option<TensorId>,
    /// Bytes of distinct retained backing allocations within this node.
    /// Shared allocations may be counted again by a different node.
    pub snapshot_bytes: usize,
    /// Available on supplied roots and when recorded by diagnostic mode.
    pub shape: Option<Shape>,
    pub dtype: Option<DType>,
}

/// An owned graph description. Dropping all original tensors can free the
/// reverse graph and its saved storages while this description remains live.
#[derive(Debug, Clone)]
pub struct Graph {
    roots: Box<[TensorId]>,
    nodes: Box<[GraphNode]>,
}

impl Graph {
    /// Root ids in the order requested, including repetitions.
    pub fn roots(&self) -> &[TensorId] {
        &self.roots
    }
    /// Unique nodes in deterministic traversal order.
    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    /// Serialize metadata and edges without any tensor data.
    pub fn to_json(&self) -> String {
        let roots = self.roots.iter().map(|id| id.as_u64()).collect::<Vec<_>>();
        let mut text = format!("{{\"roots\":{},\"nodes\":[", serde_json::json!(roots));
        for (index, n) in self.nodes.iter().enumerate() {
            if index != 0 {
                text.push(',');
            }
            let inputs = n
                .inputs
                .iter()
                .map(|id| id.map(TensorId::as_u64))
                .collect::<Vec<_>>();
            let item = serde_json::json!({
                "id":n.id.as_u64(),"op":n.op,"inputs":inputs,
                "layer":n.layer,"parent_layer":n.parent_layer,
                "outer":n.outer.map(TensorId::as_u64),
                "snapshot_bytes":n.snapshot_bytes,
                "shape":n.shape.as_ref().map(Shape::dims),
                "dtype":n.dtype.map(DType::name),
            });
            write!(text, "{item}").expect("write to string");
        }
        text.push_str("]}");
        text
    }

    /// Emit a Graphviz directed multigraph. Dashed edges identify outer
    /// projections. Edge labels are zero-based input positions.
    pub fn to_dot(&self) -> String {
        let mut text = String::from("digraph autograd {\n  rankdir=LR;\n");
        for node in &self.nodes {
            let id = node.id.as_u64();
            let mut label = format!(
                "{} #{id}\nlayer={} saved={} B",
                node.op, node.layer, node.snapshot_bytes
            );
            if let (Some(shape), Some(dtype)) = (&node.shape, node.dtype) {
                write!(label, "\n{} {:?}", dtype.name(), shape.dims()).expect("write to string");
            }
            writeln!(text, "  n{id} [label={}];", serde_json::json!(label))
                .expect("write to string");
            for (i, input) in node.inputs.iter().enumerate() {
                if let Some(parent) = input {
                    writeln!(text, "  n{} -> n{id} [label=\"{i}\"];", parent.as_u64())
                        .expect("write to string");
                } else {
                    writeln!(text,"  c{id}_{i} [label=\"constant\", shape=box];\n  c{id}_{i} -> n{id} [label=\"{i}\"];",).expect("write to string");
                }
            }
            if let Some(outer) = node.outer {
                writeln!(
                    text,
                    "  n{id} -> n{} [style=dashed, label=\"projection\"];",
                    outer.as_u64()
                )
                .expect("write to string");
            }
        }
        for (i, root) in self.roots.iter().enumerate() {
            writeln!(
                text,
                "  out{i} [label=\"output[{i}]\", shape=box];\n  n{} -> out{i};",
                root.as_u64()
            )
            .expect("write to string");
        }
        text.push_str("}\n");
        text
    }
}

/// Inspect the union of existing graphs. No reverse operations are executed.
pub fn graph(outputs: &[Tensor]) -> Result<Graph> {
    if outputs.is_empty() {
        return Err(Error::InvalidArgument {
            op: "graph",
            reason: "expected at least one output",
        });
    }
    let mut roots = Vec::with_capacity(outputs.len());
    let mut metadata = HashMap::new();
    let mut pending = Vec::with_capacity(outputs.len());
    for (i, output) in outputs.iter().enumerate() {
        let root = output.history().ok_or_else(|| {
            Error::Autograd(AutogradError {
                op: "graph",
                kind: AutogradErrorKind::NoGraph,
                dtype: output.dtype(),
                reason: format!(
                    "output {i} with shape {:?} has no gradient history",
                    output.dims()
                )
                .into(),
            })
        })?;
        roots.push(root.id);
        metadata.insert(root.id, (output.shape(), output.dtype()));
        pending.push(root.as_ref());
    }
    pending.reverse();
    let mut visited = HashSet::new();
    let mut nodes = Vec::new();
    while let Some(node) = pending.pop() {
        if !visited.insert(node.id) {
            continue;
        }
        if let Some(outer) = node.outer.as_deref() {
            pending.push(outer);
        }
        let inputs = match &node.kind {
            NodeKind::Leaf { .. } => Box::default(),
            NodeKind::Op { inputs, .. } => {
                pending.extend(inputs.iter().rev().filter_map(Option::as_deref));
                inputs.iter().map(|p| p.as_ref().map(|v| v.id)).collect()
            }
        };
        let info = metadata.get(&node.id).copied().or_else(|| node.metadata());
        nodes.push(GraphNode {
            id: node.id,
            op: node.op_name(),
            inputs,
            layer: node.layer.id.as_u64(),
            parent_layer: node.layer.parent.as_u64(),
            outer: node.outer.as_ref().map(|n| n.id),
            snapshot_bytes: node.snapshot_bytes(),
            shape: info.map(|(s, _)| s.clone()),
            dtype: info.map(|(_, d)| d),
        });
    }
    Ok(Graph {
        roots: roots.into_boxed_slice(),
        nodes: nodes.into_boxed_slice(),
    })
}

impl Tensor {
    /// Inspect the reverse graph rooted at this tracked tensor.
    pub fn graph(&self) -> Result<Graph> {
        graph(std::slice::from_ref(self))
    }
}
