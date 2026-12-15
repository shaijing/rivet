//! A homogeneous linear language. Only a checked map can be transposed.
//! Coefficients are parameters of the program, never literals in the code.
pub(crate) mod batched;
pub use batched::LinearBatchStats;
mod branch;
mod budget;
mod build;
mod jvp;
mod remat;
pub use remat::RematPolicy;
mod dialect;
mod expression;
pub(super) use expression::reverse_expr;
pub use expression::{
    ExprLinearMap, hessian_expr, hvp_expr, linear_transpose_expr, linearize_expr,
};
mod custom;
mod nested;
pub(crate) mod special;
pub use custom::CustomDerivative;
pub(super) use custom::FrozenCustom;
pub(super) mod index;
pub(super) mod matrix;
pub(crate) mod nonlinear;
pub use build::LinearizedProgram;
pub(crate) use build::{batch_restriction, freeze_tape};
pub(crate) mod fragment;
pub(crate) use fragment::TapeFragment;
pub(crate) use jvp::{Bilinear, JvpRule};
mod symbolic;
mod transpose;
mod verify;
pub use transpose::transpose;

use super::{Primitive, Program, TensorSpec, Trace};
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
        pub(crate) struct $name(pub(super) ArenaId,pub(super) usize);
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
pub(crate) enum Action<R> {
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
    pub(crate) fn primitive(&self) -> Primitive {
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
    pub(crate) fn map<S>(&self, mut f: impl FnMut(&R) -> S) -> Action<S> {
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
    Mask(ResidualId, TangentId),
    DeviceCopy(crate::Device, TangentId),
    Factor(super::MatrixFunction, ResidualId, TangentId, bool),
    Barrier(CustomDerivative, Vec<ResidualId>, TangentId),
    Zero(TensorSpec),
    Add(TangentId, TangentId),
    Matrix(matrix::Matrix, TangentId),
    Replay(Arc<LinearizedProgram>, ResidualId, TangentId, bool),
    Loop(crate::ir::loops::Loop, Vec<ResidualId>, TangentId),
    Branch(Box<branch::Selection>, TangentId),
    Apply(Action<ResidualId>, TangentId),
}

struct Draft {
    arena: ArenaId,
    inputs: usize,
    residuals: Vec<TensorSpec>,
    specs: Vec<TensorSpec>,
    builder: Option<crate::ir::portable::linear::OpenLinear>,
    bindings: Vec<dialect::Binding>,
    bound: usize,
    reverse: bool,
}

#[derive(Debug)]
struct Code {
    plan: crate::ir::portable::linear::FrozenLinear,
    specs: Vec<TensorSpec>,
    inputs: usize,
    residuals: Vec<TensorSpec>,
    bindings: Vec<dialect::Binding>,
    lowered: Program,
    recovery: Option<Program>,
    schema: OnceLock<crate::ir::ResidualSchema>,
    sparse: std::sync::Mutex<Option<symbolic::Specialization>>,
    transpose: OnceLock<VerifiedLinearProgram>,
}

/// Opaque, immutable proof of a checked direction-only program.
/// A general program does not provide this proof.
///
/// ```compile_fail,E0308
/// use rivet_core::ir::{Program,transpose};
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
            builder: None,
            bindings: vec![],
            bound: 0,
            reverse: false,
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
            LinearOp::DeviceCopy(target, x) => {
                infer(Primitive::DeviceCopy(target.clone()), &[get(*x)?])
            }
            LinearOp::Factor(f, r, x, reverse) => {
                let a = self
                    .residuals
                    .get(r.1)
                    .filter(|_| r.0 == self.arena)
                    .ok_or_else(|| invalid("factor", limit, "invalid residual"))?;
                infer(f.linear(*reverse), &[a, get(*x)?])
            }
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
            LinearOp::Loop(l, rs, x) => {
                let mut args = rs
                    .iter()
                    .map(|r| {
                        self.residuals
                            .get(r.1)
                            .filter(|_| r.0 == self.arena)
                            .ok_or_else(|| invalid("loop", limit, "invalid loop residual"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                args.push(get(*x)?);
                l.infer(&args)
            }
            LinearOp::Branch(branch, x) => branch.infer(self, get(*x)?),
            LinearOp::Mask(r, x) => {
                let mask = self
                    .residuals
                    .get(r.1)
                    .filter(|_| r.0 == self.arena)
                    .ok_or_else(|| invalid("mask", limit, "invalid residual"))?;
                let d = get(*x)?;
                let out = infer(Primitive::WhereCond, &[mask, d, d])?;
                if &out != d {
                    return Err(invalid("mask", limit, "implicit expansion of a direction"));
                }
                Ok(out)
            }
            LinearOp::Matrix(m, x) => m.infer(self, get(*x)?),
            LinearOp::Barrier(_, _, x) => Ok(get(*x)?.clone()),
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
        let spec = self.infer(&op, id.1)?;
        self.emit(op, &spec)?;
        self.specs.push(spec);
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
    // Residuals come first; tangent IDs translate through the value table.
    // A typed zero becomes a scalar broadcast only at a material use.
    fn lower(&self, plan: &crate::ir::portable::linear::FrozenLinear) -> Result<Program> {
        Ok(self.lower_masked(plan, None)?.0)
    }
    fn lower_masked(
        &self,
        plan: &crate::ir::portable::linear::FrozenLinear,
        mask: Option<&[bool]>,
    ) -> Result<(Program, Vec<bool>)> {
        let mut inputs = self.residuals.clone();
        inputs.extend(
            self.specs[..self.inputs]
                .iter()
                .enumerate()
                .filter(|(i, _)| mask.is_none_or(|m| m[*i]))
                .map(|(_, s)| s.clone()),
        );
        use crate::ir::portable::linear::Lowered;
        let mut trace = Trace::new(&inputs)?;
        let emit = |i: usize, op: Lowered<'_>, args: &[usize]| -> Result<usize> {
            let spec = &self.specs[self.inputs + i];
            match op {
                Lowered::Tensor(op, ty) => trace.push_tensor(op, args, ty, &spec.device),
                Lowered::Call(step) => {
                    let direction = *args.last().expect("verified linear call direction");
                    let (op, operands) = match self.decode(step, spec, &self.bindings)? {
                        LinearOp::Mask(r, _) => {
                            let zero =
                                build::coefficient_op(Primitive::Scalar(0., spec.dtype), spec)?;
                            let zero_spec = zero.infer(&[])?;
                            let id = trace.push(zero, &[], &zero_spec)?;
                            (Primitive::WhereCond, vec![r.1, direction, id])
                        }
                        LinearOp::DeviceCopy(d, _) => (Primitive::DeviceCopy(d), vec![direction]),
                        LinearOp::Factor(f, r, _, reverse) => {
                            (f.linear(reverse), vec![r.1, direction])
                        }
                        LinearOp::Replay(pair, r, _, reverse) => {
                            let coefficients = pair.primal();
                            let mut actual = coefficients
                                .pruned_outputs(&coefficients.outputs()[1..])
                                .append_region(&mut trace, vec![r.1])?;
                            actual.push(direction);
                            let body = if reverse {
                                transpose(pair.linear())?
                            } else {
                                pair.linear().clone()
                            };
                            return Ok(body.lowered().append_region(&mut trace, actual)?[0]);
                        }
                        LinearOp::Loop(l, rs, _) => (
                            Primitive::Loop(l),
                            rs.iter().map(|r| r.1).chain([direction]).collect(),
                        ),
                        LinearOp::Branch(branch, x) => branch.lower(self, x, direction)?,
                        LinearOp::Barrier(c, rs, _) => (
                            Primitive::Custom(c),
                            std::iter::once(direction)
                                .chain(rs.iter().map(|r| r.1))
                                .collect(),
                        ),
                        LinearOp::Apply(Action::Index(index), _) => {
                            (Primitive::Index(index), vec![direction])
                        }
                        _ => return Err(invalid("linear.call", i, "invalid binding")),
                    };
                    trace.push(op, &operands, spec)
                }
            }
        };
        if let Some(active) = mask {
            let ids = plan.lower_symbolic(active, crate::ir::staging::compilation, emit)?;
            let present = ids.iter().map(Option::is_some).collect();
            let outputs = ids.into_iter().flatten().collect::<Vec<_>>();
            Ok((trace.finish(inputs, &outputs)?.pruned(), present))
        } else {
            let outputs = plan.lower_into(emit)?;
            Ok((trace.finish(inputs, &outputs)?, vec![]))
        }
    }
}

impl VerifiedLinearProgram {
    pub(in crate::ir) fn lowered(&self) -> &Program {
        &self.0.lowered
    }
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.0.specs[..self.0.inputs]
    }
    pub fn output_specs(&self) -> Vec<TensorSpec> {
        self.0.lowered.output_specs()
    }
    pub fn residual_specs(&self) -> &[TensorSpec] {
        self.0
            .recovery
            .as_ref()
            .map_or(&self.0.residuals, |p| p.inputs())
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

    /// Available for staged primal/linear pairs. A standalone linear proof
    /// does not describe the origins of its supplied coefficients.
    pub fn residual_schema(&self) -> Option<&crate::ir::ResidualSchema> {
        self.program.0.schema.get()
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
