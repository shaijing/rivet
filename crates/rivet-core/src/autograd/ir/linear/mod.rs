//! A homogeneous linear language. Only a checked map can be transposed.
//! Coefficients are parameters of the program, never literals in the code.
pub(in crate::autograd) mod batched;
pub use batched::LinearBatchStats;
mod branch;
mod build;
mod expression;
pub use expression::{
    ExprLinearMap, hessian_expr, hvp_expr, linear_transpose_expr, linearize_expr,
};
mod custom;
mod nested;
mod special;
pub use custom::CustomDerivative;
pub(super) mod index;
pub(super) mod matrix;
pub(in crate::autograd) mod nonlinear;
pub use build::LinearizedProgram;
pub(in crate::autograd) use build::{batch_restriction, freeze_tape};
pub(super) mod fragment;
pub(crate) use fragment::TapeFragment;
mod transpose;
mod verify;
pub use transpose::transpose;

use super::{Instruction, Primitive, Program, TensorSpec};
use crate::autograd::{AutogradError, AutogradErrorKind, mode};
use crate::{DType, Error, Result, Shape, Tensor};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU64, Ordering},
};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct ArenaId(u64);
impl ArenaId {
    pub(super) fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

macro_rules! ids {
    ($($name:ident),+) => {$(
        #[derive(Copy,Clone,Debug,PartialEq,Eq,Hash)]
        pub(super) struct $name(pub(super) ArenaId,pub(super) usize);
    )+}
}
ids!(ValueId, ResidualId, TangentId);

fn error(kind: AutogradErrorKind, op: &'static str, dtype: DType, reason: String) -> Error {
    Error::Autograd(AutogradError {
        kind,
        op,
        dtype,
        reason: reason.into(),
    })
}
fn invalid(op: &'static str, idx: usize, reason: impl std::fmt::Display) -> Error {
    error(
        AutogradErrorKind::InvalidProgram,
        op,
        DType::F64,
        format!("verify_linear > {op} at instruction {idx}: {reason}"),
    )
}

/// A unary linear action. A scale may broadcast the coefficient only.
/// Direction broadcasting is always explicit so its adjoint has known axes.
#[derive(Clone, Debug)]
pub(in crate::autograd) enum Action<R> {
    Scale(R),
    Cast(DType, DType),
    Neg,
    Broadcast(Shape),
    Sum(Vec<usize>, bool),
    Reshape(Shape),
    Permute(Vec<usize>),
    Index(index::IndexAction),
}

impl<R> Action<R> {
    pub(in crate::autograd) fn primitive(&self) -> Primitive {
        match self {
            Self::Scale(_) => Primitive::Mul,
            Self::Cast(_, to) => Primitive::Cast(*to),
            Self::Neg => Primitive::Neg,
            Self::Broadcast(s) => Primitive::Broadcast(s.clone()),
            Self::Sum(a, k) => Primitive::Sum(a.clone(), *k),
            Self::Reshape(s) => Primitive::Reshape(s.clone()),
            Self::Permute(a) => Primitive::Permute(a.clone()),
            Self::Index(action) => Primitive::Index(action.clone()),
        }
    }
    pub(in crate::autograd) fn map<S>(&self, mut f: impl FnMut(&R) -> S) -> Action<S> {
        match self {
            Self::Scale(r) => Action::Scale(f(r)),
            Self::Cast(from, to) => Action::Cast(*from, *to),
            Self::Neg => Action::Neg,
            Self::Broadcast(s) => Action::Broadcast(s.clone()),
            Self::Sum(a, k) => Action::Sum(a.clone(), *k),
            Self::Reshape(s) => Action::Reshape(s.clone()),
            Self::Permute(a) => Action::Permute(a.clone()),
            Self::Index(action) => Action::Index(action.clone()),
        }
    }
}

#[derive(Clone, Debug)]
enum LinearOp {
    Zero(TensorSpec),
    Add(TangentId, TangentId),
    Matrix(matrix::Matrix, TangentId),
    Replay(Arc<LinearizedProgram>, ResidualId, TangentId, bool),
    Branch(Box<branch::Selection>, TangentId),
    Apply(Action<ResidualId>, TangentId),
}

#[derive(Debug)]
struct Draft {
    arena: ArenaId,
    inputs: usize,
    residuals: Vec<TensorSpec>,
    specs: Vec<TensorSpec>,
    ops: Vec<LinearOp>,
}

#[derive(Debug)]
struct Code {
    body: Draft,
    outputs: Vec<TangentId>,
    lowered: Program,
    transpose: OnceLock<VerifiedLinearProgram>,
}

/// Opaque, immutable proof of a checked direction-only program.
/// A general program does not provide this proof.
///
/// ```compile_fail,E0308
/// use rivet_core::autograd::{Program,transpose};
/// fn illegal(program:&Program) { let _=transpose(program); }
/// ```
#[derive(Clone, Debug)]
pub struct VerifiedLinearProgram(Arc<Code>);

/// A reusable linear program bound to one immutable evaluation environment.
#[derive(Clone)]
pub struct LinearMap {
    program: VerifiedLinearProgram,
    residuals: Arc<[Tensor]>,
    parent: mode::TraceId,
}

impl Draft {
    fn new(inputs: &[TensorSpec]) -> Self {
        Self {
            arena: ArenaId::fresh(),
            inputs: inputs.len(),
            residuals: vec![],
            specs: inputs.to_vec(),
            ops: vec![],
        }
    }
    fn input(&self, i: usize) -> TangentId {
        TangentId(self.arena, i)
    }
    fn residual(&mut self, s: TensorSpec) -> ResidualId {
        let id = ResidualId(self.arena, self.residuals.len());
        self.residuals.push(s);
        id
    }
    fn spec(&self, id: TangentId, limit: usize) -> Result<&TensorSpec> {
        if id.0 != self.arena || id.1 >= limit {
            return Err(invalid(
                "operand",
                limit,
                "cross-arena or undefined tangent",
            ));
        }
        self.specs
            .get(id.1)
            .ok_or_else(|| invalid("operand", limit, "unknown tangent"))
    }
    fn infer(&self, op: &LinearOp, limit: usize) -> Result<TensorSpec> {
        let get = |id| self.spec(id, limit);
        let infer =
            |p: Primitive, xs: &[&TensorSpec]| p.infer(xs).map_err(|e| invalid(p.name(), limit, e));
        match op {
            LinearOp::Replay(pair, r, x, reverse) => {
                if r.0 != self.arena || self.residuals.get(r.1) != pair.primal().inputs().first() {
                    return Err(invalid("checkpoint", limit, "wrong region residual"));
                }
                let body = if *reverse {
                    transpose(pair.linear())?
                } else {
                    pair.linear().clone()
                };
                if body.inputs() != std::slice::from_ref(get(*x)?) {
                    return Err(invalid("checkpoint", limit, "wrong direction signature"));
                }
                Ok(body.output_specs().remove(0))
            }
            LinearOp::Branch(branch, x) => branch.infer(self, get(*x)?),
            LinearOp::Matrix(m, x) => m.infer(self, get(*x)?),
            LinearOp::Zero(s) => Ok(s.clone()),
            LinearOp::Add(a, b) => {
                if get(*a)? != get(*b)? {
                    return Err(invalid("add", limit, "tangent specs differ"));
                }
                Ok(get(*a)?.clone())
            }
            LinearOp::Apply(action, x) => {
                let s = get(*x)?;
                if let Action::Cast(from, _) = action
                    && *from != s.dtype
                {
                    return Err(invalid(
                        "cast",
                        limit,
                        "cast source type differs from tangent",
                    ));
                }
                if let Action::Scale(r) = action {
                    let coef = self
                        .residuals
                        .get(r.1)
                        .filter(|_| r.0 == self.arena)
                        .ok_or_else(|| {
                            invalid("scale", limit, "cross-arena or unknown residual")
                        })?;
                    let out = infer(Primitive::Mul, &[s, coef])?;
                    if out != *s {
                        return Err(invalid("scale", limit, "implicit expansion of a direction"));
                    }
                    Ok(out)
                } else {
                    infer(action.primitive(), &[s])
                }
            }
        }
    }
    fn push(&mut self, op: LinearOp) -> Result<TangentId> {
        let id = TangentId(self.arena, self.specs.len());
        self.specs.push(self.infer(&op, id.1)?);
        self.ops.push(op);
        Ok(id)
    }
    fn apply(&mut self, action: Action<ResidualId>, v: TangentId) -> Result<TangentId> {
        self.push(LinearOp::Apply(action, v))
    }
    fn expand(&mut self, v: TangentId, shape: &Shape) -> Result<TangentId> {
        if self.spec(v, self.specs.len())?.shape == *shape {
            Ok(v)
        } else {
            self.apply(Action::Broadcast(shape.clone()), v)
        }
    }
    fn add(&mut self, slot: &mut Option<TangentId>, v: TangentId) -> Result<()> {
        *slot = Some(if let Some(prev) = *slot {
            self.push(LinearOp::Add(prev, v))?
        } else {
            v
        });
        Ok(())
    }
    fn finish(self, outputs: Vec<TangentId>) -> Result<VerifiedLinearProgram> {
        if self.inputs.checked_add(self.ops.len()) != Some(self.specs.len()) {
            return Err(invalid("signature", 0, "invalid definition count"));
        }
        for (idx, s) in self.specs.iter().chain(&self.residuals).enumerate() {
            if !matches!(s.dtype, DType::F32 | DType::F64) || !s.device.is_cpu() {
                return Err(invalid("signature", idx, "unsupported tangent type"));
            }
            TensorSpec::new(&s.shape, s.dtype, s.device.clone())?;
        }
        for (i, op) in self.ops.iter().enumerate() {
            let id = self.inputs + i;
            if self.infer(op, id)? != self.specs[id] {
                return Err(invalid(
                    "result",
                    id,
                    "declared result disagrees with inference",
                ));
            }
        }
        for &id in &outputs {
            self.spec(id, self.specs.len())?;
        }
        let lowered = self.lower(&outputs)?;
        Ok(VerifiedLinearProgram(Arc::new(Code {
            body: self,
            outputs,
            lowered,
            transpose: OnceLock::new(),
        })))
    }

    // Residuals come first; tangent IDs translate through the value table.
    // A typed zero becomes a scalar broadcast only at a material use.
    fn lower(&self, outputs: &[TangentId]) -> Result<Program> {
        let mut inputs = self.residuals.clone();
        inputs.extend_from_slice(&self.specs[..self.inputs]);
        let mut ids = (self.residuals.len()..inputs.len()).collect::<Vec<_>>();
        let mut steps = Vec::new();
        for (i, op) in self.ops.iter().enumerate() {
            let spec = self.specs[self.inputs + i].clone();
            let (op, args) = match op {
                LinearOp::Replay(pair, r, x, reverse) => {
                    let mut coefficients = pair.primal().clone();
                    coefficients.outputs.remove(0);
                    let mut args =
                        coefficients
                            .pruned()
                            .append_region(inputs.len(), &mut steps, vec![r.1]);
                    args.push(ids[x.1]);
                    let body = if *reverse {
                        transpose(pair.linear())?
                    } else {
                        pair.linear().clone()
                    };
                    ids.push(body.0.lowered.append_region(inputs.len(), &mut steps, args)[0]);
                    continue;
                }
                LinearOp::Branch(branch, x) => branch.lower(self, *x, ids[x.1])?,
                LinearOp::Matrix(m, x) => {
                    let mut id = m.factor.1;
                    let c = &self.residuals[id];
                    if let Some(op) = m.transform(c) {
                        let spec = op.infer(&[c])?;
                        steps.push(Instruction {
                            op,
                            args: vec![id],
                            spec,
                        });
                        id = inputs.len() + steps.len() - 1;
                    }
                    (Primitive::Matmul, m.operands(ids[x.1], id).to_vec())
                }
                LinearOp::Zero(s) => {
                    let id = inputs.len() + steps.len();
                    steps.push(Instruction {
                        op: Primitive::Scalar(0., s.dtype),
                        args: vec![],
                        spec: TensorSpec::new((), s.dtype, s.device.clone())?,
                    });
                    (Primitive::Broadcast(s.shape.clone()), vec![id])
                }
                LinearOp::Add(a, b) => (Primitive::Add, vec![ids[a.1], ids[b.1]]),
                LinearOp::Apply(action, x) => {
                    let mut args = vec![ids[x.1]];
                    if let Action::Scale(r) = action {
                        args.push(r.1);
                    }
                    (action.primitive(), args)
                }
            };
            ids.push(inputs.len() + steps.len());
            steps.push(Instruction { op, args, spec });
        }
        let program = Program::new(inputs, steps, outputs.iter().map(|id| ids[id.1]).collect());
        program.validate()?;
        Ok(program)
    }
}

impl VerifiedLinearProgram {
    #[cfg(feature = "cuda")]
    pub(super) fn lowered(&self) -> &Program {
        &self.0.lowered
    }
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.0.body.specs[..self.0.body.inputs]
    }
    pub fn output_specs(&self) -> Vec<TensorSpec> {
        self.0.lowered.output_specs()
    }
    pub fn residual_specs(&self) -> &[TensorSpec] {
        &self.0.body.residuals
    }
    /// Consumer instruction positions in residual slot order.
    pub fn residual_uses(&self) -> Vec<Vec<usize>> {
        let mut uses = vec![Vec::new(); self.residual_specs().len()];
        for (i, op) in self.0.body.ops.iter().enumerate() {
            if let LinearOp::Branch(branch, _) = op {
                for r in &branch.captures {
                    uses[r.1].push(i);
                }
            }
            if let LinearOp::Replay(_, r, _, _)
            | LinearOp::Apply(Action::Scale(r), _)
            | LinearOp::Matrix(matrix::Matrix { factor: r, .. }, _) = op
            {
                uses[r.1].push(i);
            }
        }
        uses
    }
    pub fn instructions(&self) -> Vec<&'static str> {
        self.0
            .body
            .ops
            .iter()
            .map(|op| match op {
                LinearOp::Replay(..) => "checkpoint",
                LinearOp::Branch(_, _) => "branch",
                LinearOp::Matrix(m, _) => {
                    if m.left {
                        "left_matmul"
                    } else {
                        "right_matmul"
                    }
                }
                LinearOp::Zero(_) => "zero",
                LinearOp::Add(..) => "add",
                LinearOp::Apply(Action::Scale(_), _) => "scale",
                LinearOp::Apply(a, _) => a.primitive().name(),
            })
            .collect()
    }
    pub fn bind(&self, values: &[Tensor]) -> Result<LinearMap> {
        check_slots(
            self.residual_specs(),
            values,
            "bind",
            AutogradErrorKind::ResidualMismatch,
        )?;
        Ok(LinearMap {
            program: self.clone(),
            residuals: values.into(),
            parent: mode::active().id,
        })
    }
}
fn check_slots(
    specs: &[TensorSpec],
    values: &[Tensor],
    op: &'static str,
    kind: AutogradErrorKind,
) -> Result<()> {
    if specs.len() != values.len() {
        return Err(error(
            kind,
            op,
            specs.first().map_or(DType::F64, |s| s.dtype),
            format!(
                "{op}: expected {} leaves, got {}",
                specs.len(),
                values.len()
            ),
        ));
    }
    for (i, (spec, t)) in specs.iter().zip(values).enumerate() {
        if spec.check(t).is_err() {
            return Err(error(
                kind,
                op,
                spec.dtype,
                format!(
                    "{op} > leaf[{i}]: expected {spec:?}, got {:?}",
                    TensorSpec::of(t)
                ),
            ));
        }
        if let Some(node) = t.history()
            && !mode::active().contains(&node.layer)
        {
            return Err(crate::autograd::higher_order(op, t.dtype()));
        }
    }
    Ok(())
}
// Valid for comparisons while the residual environment holds the allocation.
#[derive(PartialEq, Eq, Hash)]
struct StorageId(*const crate::Storage);

impl LinearMap {
    /// Total bytes in distinct backing stores held by dynamic residuals.
    /// Views pin the entire store. Static program attributes are excluded.
    pub fn residual_bytes(&self) -> usize {
        let mut seen = std::collections::HashSet::new();
        self.residuals
            .iter()
            .filter(|v| seen.insert(StorageId(v.weak_storage().as_ptr())))
            .map(|v| v.storage_len().saturating_mul(v.dtype().size_in_bytes()))
            .fold(0, usize::saturating_add)
    }

    pub fn program(&self) -> &VerifiedLinearProgram {
        &self.program
    }
    pub fn residuals(&self) -> &[Tensor] {
        &self.residuals
    }
    pub fn apply(&self, directions: &[Tensor]) -> Result<Vec<Tensor>> {
        check_slots(
            self.program.inputs(),
            directions,
            "linear_apply",
            AutogradErrorKind::SeedMismatch,
        )?;
        self.execute(&self.program.0.lowered, directions)
    }
    fn execute(&self, p: &Program, directions: &[Tensor]) -> Result<Vec<Tensor>> {
        let active = mode::active();
        if !active.contains_id(self.parent) {
            return Err(crate::autograd::higher_order("linear_apply", DType::F64));
        }
        let _record = mode::GradModeGuard::new(!active.id.is_eager());
        let args = self
            .residuals
            .iter()
            .chain(directions)
            .map(|x| {
                if x.history().is_some_and(|n| n.layer.id.is_eager()) {
                    x.detach()
                } else {
                    x.clone()
                }
            })
            .collect::<Vec<_>>();
        p.run(&args)
    }
    pub fn apply_once(self, directions: &[Tensor]) -> Result<Vec<Tensor>> {
        self.apply(directions)
    }
    pub fn transpose(&self) -> Result<Self> {
        Ok(Self {
            program: transpose(&self.program)?,
            residuals: self.residuals.clone(),
            parent: self.parent,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proof_checks_arena_bounds_and_declared_results() -> Result<()> {
        let spec = TensorSpec::new((), DType::F64, crate::Device::Cpu)?;
        let mut a = Draft::new(std::slice::from_ref(&spec));
        let mut b = Draft::new(std::slice::from_ref(&spec));
        let foreign = b.residual(spec);
        assert!(a.apply(Action::Neg, b.input(0)).is_err());
        assert!(a.apply(Action::Scale(foreign), a.input(0)).is_err());
        assert!(a.apply(Action::Neg, a.input(1)).is_err());
        let v = a.apply(Action::Neg, a.input(0))?;
        a.specs[v.1].shape = Shape::from([1]);
        assert!(a.finish(vec![v]).is_err());
        Ok(())
    }
}
