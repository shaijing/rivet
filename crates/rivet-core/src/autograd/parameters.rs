//! Heterogeneous trees for models with nested parameters and static options.
//! Map entries retain insertion order. Tensor occurrences are independent
//! positional variables, even when more than one occurrence shares an id.
use super::{
    DetachAux, Linearization, MultiPullback, PyTreeKey, PyTreeNode, SymbolicLinearization, Tangent,
    TensorTree, hessian_outputs, hvp_many, jacfwd_many, jacrev_many, linearize_many,
    linearize_symbolic_many, try_vjp_leaves,
};
use crate::{Error, Result, Tensor};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Config {
    None,
    Bool(bool),
    Integer(i64),
    Float(f64),
    Text(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Config>),
}

#[derive(Clone, Debug)]
pub enum Tree<T = Tensor> {
    Leaf(T),
    Static(Config),
    Tuple(Vec<Self>),
    List(Vec<Self>),
    Map(Vec<(String, Self)>),
    Custom(PyTreeNode<PyTreeKey, Config, Self>),
}

impl<T> Tree<T> {
    fn map<U>(self, change: &mut impl FnMut(T) -> Tree<U>, keep_config: bool) -> Tree<U> {
        match self {
            Self::Leaf(x) => change(x),
            Self::Custom(node) => Tree::Custom(PyTreeNode::new(
                node.key,
                node.metadata,
                node.children
                    .into_iter()
                    .map(|v| v.map(change, keep_config))
                    .collect(),
            )),
            Self::Static(c) => Tree::Static(if keep_config { c } else { Config::None }),
            Self::Tuple(xs) => {
                Tree::Tuple(xs.into_iter().map(|x| x.map(change, keep_config)).collect())
            }
            Self::List(xs) => {
                Tree::List(xs.into_iter().map(|x| x.map(change, keep_config)).collect())
            }
            Self::Map(xs) => Tree::Map(
                xs.into_iter()
                    .map(|(k, x)| (k, x.map(change, keep_config)))
                    .collect(),
            ),
        }
    }

    // Tensor values and symbolic directions share one structural check.
    // Visit by occurrence, including aliases, in the order used by flatten.
    fn visit_leaves<'a>(&'a self, spec: &Tree<()>, visit: &mut impl FnMut(&'a T)) -> Result<()> {
        match (self, spec) {
            (Tree::Leaf(x), Tree::Leaf(())) => visit(x),
            (Tree::Custom(x), Tree::Custom(y))
                if x.key == y.key
                    && x.metadata == y.metadata
                    && x.children.len() == y.children.len() =>
            {
                for (a, b) in x.children.iter().zip(&y.children) {
                    a.visit_leaves(b, visit)?;
                }
            }
            (Tree::Static(Config::None), Tree::Static(_)) => {}
            (Tree::Static(x), Tree::Static(y)) if x == y => {}
            (Tree::Tuple(xs), Tree::Tuple(ys)) | (Tree::List(xs), Tree::List(ys))
                if xs.len() == ys.len() =>
            {
                for (x, y) in xs.iter().zip(ys) {
                    x.visit_leaves(y, visit)?;
                }
            }
            (Tree::Map(xs), Tree::Map(ys)) if xs.len() == ys.len() => {
                for ((a, x), (b, y)) in xs.iter().zip(ys) {
                    if a != b {
                        return Err(invalid("map keys or insertion order differ"));
                    }
                    x.visit_leaves(y, visit)?;
                }
            }
            _ => {
                return Err(invalid(
                    "parameter trees differ in structure or configuration",
                ));
            }
        }
        Ok(())
    }

    fn paths(&self, path: &str, paths: &mut Vec<String>) {
        match self {
            Self::Leaf(_) => paths.push(path.to_owned()),
            Self::Static(_) => {}
            Self::Tuple(xs) | Self::List(xs) | Self::Custom(PyTreeNode { children: xs, .. }) => {
                for (i, x) in xs.iter().enumerate() {
                    x.paths(&format!("{path}[{i}]"), paths);
                }
            }
            Self::Map(xs) => {
                for (k, x) in xs {
                    x.paths(&format!("{path}[{k:?}]"), paths);
                }
            }
        }
    }
}

impl DetachAux for Tree {
    fn detach_aux(self) -> Self {
        self.map(&mut |x| Tree::Leaf(x.detach()), true)
    }
}

/// Structure and logical alias positions. Holds no tensor storage.
#[derive(Clone, Debug)]
pub struct TreeSpec {
    shape: Tree<()>,
    aliases: Vec<usize>,
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "tensor_tree",
        reason,
    }
}

impl TreeSpec {
    pub fn aliases(&self) -> &[usize] {
        &self.aliases
    }
    pub fn paths(&self) -> Vec<String> {
        let mut paths = Vec::with_capacity(self.aliases.len());
        self.shape.paths("$", &mut paths);
        paths
    }
    /// Restore configuration and containers using exactly one tensor per occurrence.
    pub fn unflatten(&self, leaves: &[Tensor]) -> Result<Tree> {
        if self.aliases.len() != leaves.len() {
            return Err(invalid("incorrect tensor leaf count"));
        }
        let mut leaves = leaves.iter().cloned();
        Tree::unflatten(self, &mut leaves)
    }

    fn directions<T: Clone>(&self, tree: &Tree<T>) -> Result<Vec<T>> {
        let mut v = Vec::with_capacity(self.aliases.len());
        tree.visit_leaves(&self.shape, &mut |x| v.push(x.clone()))?;
        Ok(v)
    }
    fn replace<T>(&self, values: Vec<Tree<T>>) -> Result<Tree<T>> {
        if self.aliases.len() != values.len() {
            return Err(invalid("incorrect derivative count"));
        }
        let mut it = values.into_iter();
        Ok(self
            .shape
            .clone()
            .map(&mut |()| it.next().expect("validated length"), false))
    }
    fn derivatives<T>(&self, values: Vec<T>) -> Result<Tree<T>> {
        self.replace(values.into_iter().map(Tree::Leaf).collect())
    }
}

impl TensorTree for Tree {
    type Spec = TreeSpec;
    fn flatten(self, leaves: &mut Vec<Tensor>) -> TreeSpec {
        let mut seen = HashMap::new();
        let mut aliases = vec![];
        let shape = self.map(
            &mut |x| {
                aliases.push(*seen.entry(x.id()).or_insert(aliases.len()));
                leaves.push(x);
                Tree::Leaf(())
            },
            true,
        );
        TreeSpec { shape, aliases }
    }
    fn unflatten(spec: &TreeSpec, leaves: &mut impl Iterator<Item = Tensor>) -> Result<Self> {
        let mut missing = false;
        let output = spec.shape.clone().map(
            &mut |()| match leaves.next() {
                Some(x) => Tree::Leaf(x),
                None => {
                    missing = true;
                    Tree::Static(Config::None)
                }
            },
            true,
        );
        if missing {
            Err(invalid("missing leaf"))
        } else {
            Ok(output)
        }
    }
    fn visit_tensors<'a>(
        &'a self,
        spec: &Self::Spec,
        visit: &mut impl FnMut(&'a Tensor),
    ) -> Result<()> {
        self.visit_leaves(&spec.shape, visit)
    }
}

pub fn tree_flatten(tree: Tree) -> (Vec<Tensor>, TreeSpec) {
    let mut leaves = Vec::new();
    let spec = tree.flatten(&mut leaves);
    (leaves, spec)
}

pub struct TreePullback {
    input: TreeSpec,
    output: TreeSpec,
    pull: MultiPullback,
}
impl TreePullback {
    pub fn apply_once(self, seeds: &Tree) -> Result<Tree> {
        self.apply(seeds)
    }
    pub fn apply(&self, seeds: &Tree) -> Result<Tree> {
        let values = self.output.directions(seeds)?;
        let gradients = self
            .pull
            .apply(&values)
            .map_err(|e| seed_error(e, &self.output, self.pull.seed_specs(), &values))?;
        self.input.derivatives(gradients)
    }
    pub fn apply_batched(&self, seeds: &Tree, chunk_size: usize) -> Result<Tree> {
        let values = self.output.directions(seeds)?;
        let gradients = self
            .pull
            .apply_batched(&values, chunk_size)
            .map_err(|e| seed_error(e, &self.output, self.pull.seed_specs(), &values))?;
        self.input.derivatives(gradients)
    }
}

pub struct TreeLinearization {
    input: TreeSpec,
    output: TreeSpec,
    linear: Linearization,
}
/// Build a reusable transpose on structured parameters and outputs.
pub fn linear_transpose_tree<F: FnOnce(&Tree) -> Result<Tree>>(
    f: F,
    tree: Tree,
) -> Result<impl Fn(&Tree) -> Result<Tree>> {
    let (_, linear) = linearize_tree(f, tree)?;
    linear.linear.check_linear()?;
    Ok(move |seeds: &Tree| linear.transpose(seeds))
}

impl TreeLinearization {
    pub fn apply_once(self, directions: &Tree) -> Result<Tree> {
        self.apply(directions)
    }
    /// Structured tangent sweep with dispatch diagnostics.
    pub fn apply_with_stats(&self, directions: &Tree) -> Result<(Tree, super::JvpStats)> {
        let ds = self.input.directions(directions)?;
        let (values, stats) = self
            .linear
            .apply_with_stats(&ds)
            .map_err(|e| seed_error(e, &self.input, self.linear.input_specs(), &ds))?;
        Ok((self.output.derivatives(values)?, stats))
    }

    /// Apply the adjoint, preserving parameter structure and static slots.
    pub fn transpose(&self, seeds: &Tree) -> Result<Tree> {
        let ds = self.output.directions(seeds)?;
        let values = self
            .linear
            .transpose(&ds)
            .map_err(|e| seed_error(e, &self.output, self.linear.output_specs(), &ds))?;
        self.input.derivatives(values)
    }

    pub fn apply(&self, directions: &Tree) -> Result<Tree> {
        let ds = self.input.directions(directions)?;
        let values = self
            .linear
            .apply(&ds)
            .map_err(|e| seed_error(e, &self.input, self.linear.input_specs(), &ds))?;
        self.output.derivatives(values)
    }
}

/// A fixed linear map whose tangent and cotangent leaves may be symbolic.
/// The original input and output trees determine the container structure.
/// Static slots in directions and seeds accept the corresponding configuration
/// or [Config::None]. Derivative trees always use [Config::None] in these slots.
pub struct TreeSymbolicLinearization {
    input: TreeSpec,
    output: TreeSpec,
    linear: SymbolicLinearization,
}

impl TreeSymbolicLinearization {
    /// Push input directions to the output tree. Floating leaves accept
    /// [Tangent::Value], [Tangent::Zero] or [Tangent::Unused]. Integer
    /// leaves require [Tangent::NoTangent]. Constant floating outputs
    /// receive [Tangent::Zero].
    pub fn apply(&self, directions: &Tree<Tangent>) -> Result<Tree<Tangent>> {
        self.output
            .derivatives(self.linear.apply(&self.input.directions(directions)?)?)
    }

    /// Pull output cotangents back to input positions. Disconnected floating
    /// inputs receive [Tangent::Unused], including when the same tensor appears
    /// in a different, connected position.
    pub fn transpose(&self, seeds: &Tree<Tangent>) -> Result<Tree<Tangent>> {
        self.input
            .derivatives(self.linear.transpose(&self.output.directions(seeds)?)?)
    }
}

fn trace<R>(
    f: impl FnOnce(&Tree) -> Result<Tree>,
    tree: Tree,
    transform: impl FnOnce(&[Tensor], &mut dyn FnMut(&[Tensor]) -> Result<Vec<Tensor>>) -> Result<R>,
) -> Result<(TreeSpec, TreeSpec, R)> {
    let (xs, input) = tree_flatten(tree);
    let mut f = Some(f);
    let mut output = None;
    let result = transform(&xs, &mut |args| {
        let callback = f
            .take()
            .ok_or_else(|| invalid("forward callback already consumed"))?;
        let (values, spec) = tree_flatten(callback(&input.unflatten(args)?)?);
        output = Some(spec);
        Ok(values)
    })?;
    Ok((
        input,
        output.ok_or_else(|| invalid("missing output tree"))?,
        result,
    ))
}

fn trace_leaves(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    xs: &[Tensor],
) -> Result<(Vec<Tensor>, MultiPullback)> {
    try_vjp_leaves(f, xs).map_err(|e| match e {
        super::TransformError::Core(e) | super::TransformError::Callback(e) => e,
    })
}

pub fn vjp_tree(f: impl FnOnce(&Tree) -> Result<Tree>, tree: Tree) -> Result<(Tree, TreePullback)> {
    let (input, output, (ys, pull)) = trace(f, tree, |xs, callback| trace_leaves(callback, xs))?;
    Ok((
        output.unflatten(&ys)?,
        TreePullback {
            input,
            output,
            pull,
        },
    ))
}
pub fn linearize_tree(
    f: impl FnOnce(&Tree) -> Result<Tree>,
    tree: Tree,
) -> Result<(Tree, TreeLinearization)> {
    let (input, output, (ys, linear)) =
        trace(f, tree, |xs, callback| linearize_many(callback, xs))?;
    Ok((
        output.unflatten(&ys)?,
        TreeLinearization {
            input,
            output,
            linear,
        },
    ))
}
pub fn jvp_tree(
    f: impl FnOnce(&Tree) -> Result<Tree>,
    tree: Tree,
    directions: &Tree,
) -> Result<(Tree, Tree)> {
    let (ys, linear) = linearize_tree(f, tree)?;
    Ok((ys, linear.apply(directions)?))
}

/// Evaluate a structured function once, retaining a reusable linearization
/// with symbolic zeros and explicit markers for discrete leaves.
pub fn linearize_symbolic_tree(
    f: impl FnOnce(&Tree) -> Result<Tree>,
    tree: Tree,
) -> Result<(Tree, TreeSymbolicLinearization)> {
    let (input, output, (ys, linear)) = trace(f, tree, |xs, callback| {
        linearize_symbolic_many(callback, xs)
    })?;
    Ok((
        output.unflatten(&ys)?,
        TreeSymbolicLinearization {
            input,
            output,
            linear,
        },
    ))
}

/// Evaluate a structured function and a symbolic tangent in one trace.
pub fn jvp_symbolic_tree(
    f: impl FnOnce(&Tree) -> Result<Tree>,
    tree: Tree,
    directions: &Tree<Tangent>,
) -> Result<(Tree, Tree<Tangent>)> {
    let (ys, linear) = linearize_symbolic_tree(f, tree)?;
    Ok((ys, linear.apply(directions)?))
}

pub fn value_and_grad_tree(
    f: impl FnOnce(&Tree) -> Result<Tensor>,
    tree: Tree,
) -> Result<(Tensor, Tree)> {
    let (xs, input) = tree_flatten(tree);
    let (mut values, pull) = trace_leaves(|args| Ok(vec![f(&input.unflatten(args)?)?]), &xs)?;
    Ok((values.remove(0), input.derivatives(pull.apply_scalar()?)?))
}
pub fn grad_tree(f: impl FnOnce(&Tree) -> Result<Tensor>, tree: Tree) -> Result<Tree> {
    value_and_grad_tree(f, tree).map(|(_, grads)| grads)
}
pub fn hvp_tree(
    f: impl FnOnce(&Tree) -> Result<Tensor>,
    tree: Tree,
    directions: &Tree,
) -> Result<Tree> {
    let (xs, input) = tree_flatten(tree);
    input.derivatives(hvp_many(
        |args| f(&input.unflatten(args)?),
        &xs,
        &input.directions(directions)?,
    )?)
}
fn blocks(input: &TreeSpec, output: &TreeSpec, rows: Vec<Vec<Tensor>>) -> Result<Tree> {
    output.replace(
        rows.into_iter()
            .map(|row| input.derivatives(row))
            .collect::<Result<_>>()?,
    )
}
pub fn jacrev_tree(
    f: impl FnOnce(&Tree) -> Result<Tree>,
    tree: Tree,
    chunk_size: usize,
) -> Result<Tree> {
    let (input, output, rows) = trace(f, tree, |xs, cb| jacrev_many(cb, xs, chunk_size))?;
    blocks(&input, &output, rows)
}
pub fn jacfwd_tree(
    f: impl FnOnce(&Tree) -> Result<Tree>,
    tree: Tree,
    chunk_size: usize,
) -> Result<Tree> {
    let (input, output, rows) = trace(f, tree, |xs, cb| jacfwd_many(cb, xs, chunk_size))?;
    blocks(&input, &output, rows)
}
impl From<Tensor> for Tree {
    fn from(value: Tensor) -> Self {
        Self::Leaf(value)
    }
}

/// Replace each output tensor with the input tree twice. Scalar callbacks
/// returning a Tensor keep the same result structure as before.
pub fn hessian_tree<O: Into<Tree>>(
    f: impl FnOnce(&Tree) -> Result<O>,
    tree: Tree,
    chunk_size: usize,
    max_bytes: usize,
) -> Result<Tree> {
    let (input, output, all) = trace(
        |args| f(args).map(Into::into),
        tree,
        |xs, cb| hessian_outputs(cb, xs, chunk_size, max_bytes),
    )?;
    output.replace(
        all.into_iter()
            .map(|rows| blocks(&input, &input, rows))
            .collect::<Result<_>>()?,
    )
}

/// Return a structured Jacobian operator without materializing its blocks.
pub fn jacobian_operator_tree(
    f: impl FnOnce(&Tree) -> Result<Tree>,
    tree: Tree,
) -> Result<TreeLinearization> {
    linearize_tree(f, tree).map(|(_, map)| map)
}

/// Reuse the scalar gradient linearization for multiple structured directions.
pub fn hessian_operator_tree(
    f: impl FnOnce(&Tree) -> Result<Tensor>,
    tree: Tree,
) -> Result<TreeLinearization> {
    let (xs, input) = tree_flatten(tree);
    let linear = super::hessian_operator_many(|args| f(&input.unflatten(args)?), &xs)?;
    Ok(TreeLinearization {
        output: input.clone(),
        input,
        linear,
    })
}

/// Each direction tree matches the original input, and the contraction
/// retains the original output structure.
pub fn directional_tree(
    f: impl FnOnce(&Tree) -> Result<Tree>,
    tree: Tree,
    directions: &[Tree],
) -> Result<Tree> {
    let (xs, input) = tree_flatten(tree);
    let directions = directions
        .iter()
        .map(|d| input.directions(d))
        .collect::<Result<Vec<_>>>()?;
    let mut output = None;
    let values = super::directional_many(
        |args| {
            let (values, spec) = tree_flatten(f(&input.unflatten(args)?)?);
            output = Some(spec);
            Ok(values)
        },
        &xs,
        &directions,
    )?;
    output.expect("successful callback").derivatives(values)
}

/// Apply a differentiable update to the parameter leaves. The updated
/// parameters keep configuration fields, while velocity uses None slots.
pub fn sgd_step_tree(
    params: Tree,
    gradients: &Tree,
    learning_rate: &Tensor,
    velocity: Option<&Tree>,
    momentum: Option<&Tensor>,
    weight_decay: Option<&Tensor>,
) -> Result<(Tree, Tree)> {
    let (xs, spec) = tree_flatten(params);
    let g = spec.directions(gradients)?;
    let v = velocity.map(|t| spec.directions(t)).transpose()?;
    let (updated, buffers) =
        super::sgd_step_many(&xs, &g, learning_rate, v.as_deref(), momentum, weight_decay)?;
    Ok((spec.unflatten(&updated)?, spec.derivatives(buffers)?))
}

/// Decorate a failed flat seed check only after the numerical interpreter
/// reports a mismatch. A valid application never builds path strings.
fn seed_error(
    mut error: Error,
    spec: &TreeSpec,
    expected: Vec<super::TensorSpec>,
    values: &[Tensor],
) -> Error {
    if let Error::Autograd(e) = &mut error {
        e.annotate_seed(&expected, values, || spec.paths());
    }
    error
}

impl super::AutogradError {
    /// Attach the first mismatching seed path from a structured front end.
    /// Resolve paths lazily so an ordinary valid sweep does no formatting.
    pub fn annotate_seed(
        &mut self,
        expected: &[super::TensorSpec],
        values: &[Tensor],
        paths: impl FnOnce() -> Vec<String>,
    ) {
        if self.kind != super::AutogradErrorKind::SeedMismatch {
            return;
        }
        let batch = if matches!(self.op, "vjp_batched" | "linear_batched") {
            values.first().and_then(|v| v.dims().first()).copied()
        } else {
            None
        };
        let mismatch = expected.iter().zip(values).position(|(s, v)| {
            let shape = if matches!(self.op, "vjp_batched" | "linear_batched") {
                if batch.is_none() || v.dims().first().copied() != batch {
                    return true;
                }
                &v.dims()[1..]
            } else {
                v.dims()
            };
            s.dtype != v.dtype() || !s.device.same_device(v.device()) || shape != s.shape.dims()
        });
        if let Some(i) = mismatch
            && let Some(path) = paths().get(i)
        {
            self.reason = format!("{path}: {}", self.reason).into();
        }
    }
}
