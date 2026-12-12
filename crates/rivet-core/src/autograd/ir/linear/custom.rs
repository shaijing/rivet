//! A custom tangent or cotangent rule is an ordinary array program until
//! it proves homogeneous in its last argument group. Its coefficients then
//! live in a primal-only program, with one checked block per argument pair.
use super::super::{Expr, Instruction};
use super::{
    Draft, LinearOp, Primitive, Program, ResidualId, TangentId, TensorSpec, VerifiedLinearProgram,
    invalid, transpose,
};
use crate::{Result, Tensor};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
enum Mode {
    Jvp,
    Vjp { higher: bool },
    FirstOnly,
}

#[derive(Debug)]
struct Block {
    coefficients: Program,
    push: VerifiedLinearProgram,
}

#[derive(Debug)]
struct Definition {
    mode: Mode,
    result: TensorSpec,
    source: Program,
    index: usize,
    inputs: usize,
    blocks: Vec<Block>,
}

/// An immutable, checked custom derivative for one result occurrence.
/// Construct through Program::custom_jvp or Program::custom_vjp.
#[derive(Debug, Clone)]
pub struct CustomDerivative(Arc<Definition>);

fn unsupported(dtype: crate::DType) -> crate::Error {
    crate::Error::Autograd(super::AutogradError {
        kind: super::AutogradErrorKind::HigherOrderUnsupported,
        op: "custom_vjp",
        dtype,
        reason: "forward and higher-order differentiation require supports_higher_order=true"
            .into(),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Role {
    Coefficient,
    Zero,
    Linear,
}

pub(super) fn homogeneous(p: &Program, n: usize) -> Result<()> {
    use Primitive::*;
    use Role::*;
    let mut roles = vec![Coefficient; n];
    roles.resize(p.inputs.len(), Linear);
    for (i, s) in p.steps.iter().enumerate() {
        let args = s.args.iter().map(|&j| roles[j]).collect::<Vec<_>>();
        let linear = args.contains(&Linear);
        let role = match (&s.op, args.as_slice()) {
            (Scalar(0., _), []) => Zero,
            (Constant(t), []) if t.all_close(&t.zeros_like()?, 0., 0., false)? => Zero,
            (
                Neg | Reshape(_) | Permute(_) | Broadcast(_) | Cast(_) | Sum(..) | Mean(..)
                | Index(_),
                [role],
            ) => *role,
            (Add | Sub | IndexedAdd(_), [x, y]) if *x != Coefficient && *y != Coefficient => {
                if linear {
                    Linear
                } else {
                    Zero
                }
            }
            (Mul | Matmul, [Linear, Coefficient | Zero] | [Coefficient | Zero, Linear]) => Linear,
            (Div, [Linear, Coefficient]) => Linear,
            (Remat(_) | Random(_) | LoopIndex | LoopGuard | Branch(_) | Custom(_), _) => {
                return Err(invalid(
                    s.op.name(),
                    i,
                    "effects or opaque calls in custom derivative",
                ));
            }
            _ if !linear => Coefficient,
            _ => {
                return Err(invalid(
                    s.op.name(),
                    i,
                    "expected a homogeneous linear rule in directions or seeds",
                ));
            }
        };
        roles.push(role);
    }
    if p.outputs.iter().any(|&id| roles[id] == Coefficient) {
        return Err(invalid(
            "custom",
            0,
            "an output is independent of directions or seeds and is not a typed zero",
        ));
    }
    Ok(())
}

impl Block {
    fn new(rule: &Program, n: usize, position: usize, index: usize, reverse: bool) -> Result<Self> {
        let mut local = rule.clone();
        local.outputs = vec![rule.outputs[if reverse { position } else { index }]];
        let pair = local
            .pruned()
            .linearize_one(Some(n + if reverse { index } else { position }))?;
        let mut p = pair.primal().clone();
        p.outputs.remove(0);
        let mut p = p.pruned();
        // Reject a direction captured as a coefficient even if a future
        // primitive's abstract rule were to authorize it accidentally.
        if p.uses[n..p.inputs.len()].iter().any(|&x| x != 0) {
            return Err(invalid("custom", index, "direction-dependent residual"));
        }
        let remap = |id: usize| {
            if id < n {
                id
            } else {
                id - (p.inputs.len() - n)
            }
        };
        for s in &mut p.steps {
            for arg in &mut s.args {
                *arg = remap(*arg)
            }
        }
        let coefficients = Program::new(
            p.inputs[..n].to_vec(),
            p.steps,
            p.outputs.iter().copied().map(remap).collect(),
        );
        coefficients.validate()?;
        let push = if reverse {
            transpose(pair.linear())?
        } else {
            pair.linear().clone()
        };
        Ok(Self { coefficients, push })
    }
}

impl CustomDerivative {
    fn new(
        mode: Mode,
        result: TensorSpec,
        source: Program,
        index: usize,
        inputs: usize,
    ) -> Result<Self> {
        let mut blocks = vec![];
        if !matches!(mode, Mode::FirstOnly) {
            for pos in 0..inputs {
                blocks.push(Block::new(
                    &source,
                    inputs,
                    pos,
                    index,
                    matches!(mode, Mode::Vjp { .. }),
                )?);
            }
        }
        Ok(Self(Arc::new(Definition {
            mode,
            result,
            source,
            index,
            inputs,
            blocks,
        })))
    }
    pub fn name(&self) -> &'static str {
        match self.0.mode {
            Mode::Jvp => "custom_jvp",
            Mode::Vjp { .. } => "custom_vjp",
            Mode::FirstOnly => "first_order_only",
        }
    }
    pub(in crate::autograd::ir) fn arity(&self) -> usize {
        1 + self.0.inputs
    }
    pub(in crate::autograd::ir) fn key(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }
    pub(in crate::autograd::ir) fn infer(&self, inputs: &[&TensorSpec]) -> Result<TensorSpec> {
        if inputs[0] != &self.0.result
            || !inputs[1..]
                .iter()
                .copied()
                .eq(&self.0.source.inputs[..self.0.inputs])
        {
            return Err(invalid(
                self.name(),
                0,
                "custom derivative signature mismatch",
            ));
        }
        Ok(self.0.result.clone())
    }
    pub(in crate::autograd::ir) fn batched(&self, size: usize) -> Result<Self> {
        let source = self.0.source.vmap(size, &[Some(0)], &[Some(0)])?;
        let mut result = self.0.result.clone();
        let mut shape = vec![size];
        shape.extend_from_slice(result.shape.dims());
        result.shape = shape.into();
        Self::new(self.0.mode, result, source, self.0.index, self.0.inputs)
    }
    fn allow(&self, reverse: bool) -> Result<()> {
        if matches!(self.0.mode, Mode::FirstOnly)
            || !reverse && matches!(self.0.mode, Mode::Vjp { higher: false })
        {
            return Err(unsupported(self.0.result.dtype));
        }
        Ok(())
    }
    pub(in crate::autograd::ir) fn local(
        &self,
        values: &[Expr],
        step: &Instruction,
        position: usize,
        d: &Expr,
        reverse: bool,
    ) -> Result<Option<Expr>> {
        self.allow(reverse)?;
        if position == 0 {
            return Ok(None);
        }
        let block = &self.0.blocks[position - 1];
        let primals = step.args[1..]
            .iter()
            .map(|&id| values[id].clone())
            .collect::<Vec<_>>();
        let mut args = block.coefficients.replay(&primals)?;
        args.push(d.clone());
        let map = if reverse {
            transpose(&block.push)?
        } else {
            block.push.clone()
        };
        let mut value = map.0.lowered.replay(&args)?.remove(0);
        if matches!(self.0.mode, Mode::Vjp { higher: false }) {
            let barrier = Self::new(
                Mode::FirstOnly,
                value.spec().clone(),
                self.0.source.clone(),
                0,
                self.0.inputs,
            )?;
            let args = std::iter::once(&value)
                .chain(primals.iter())
                .collect::<Vec<_>>();
            value = value.bind(Primitive::Custom(barrier), &args)?;
        }
        Ok(Some(value))
    }
    pub(in crate::autograd::ir) fn execute(&self, args: &[&Tensor]) -> Result<Tensor> {
        let specs = args.iter().map(|t| TensorSpec::of(t)).collect::<Vec<_>>();
        self.infer(&specs.iter().collect::<Vec<_>>())?;
        if matches!(self.0.mode, Mode::FirstOnly) {
            if args.iter().any(|t| t.requires_grad()) && crate::autograd::is_grad_enabled() {
                return Err(unsupported(self.0.result.dtype));
            }
            return Ok(args[0].clone());
        }
        let inputs = args[1..].iter().map(|&x| x.clone()).collect::<Vec<_>>();
        let reverse = matches!(self.0.mode, Mode::Vjp { .. });
        let higher = !matches!(self.0.mode, Mode::Vjp { higher: false });
        let rule = self.clone();
        crate::autograd::custom::staged(&inputs, args[0], reverse, higher, move |p, d| {
            let mut outputs = vec![];
            for (i, block) in rule.0.blocks.iter().enumerate() {
                let mut args = block.coefficients.run(p)?;
                args.push(d[if reverse { 0 } else { i }].clone());
                let map = if reverse {
                    transpose(&block.push)?
                } else {
                    block.push.clone()
                };
                let value = map.0.lowered.run(&args)?.remove(0);
                if !reverse && !outputs.is_empty() {
                    outputs[0] = value.add(&outputs[0])?
                } else {
                    outputs.push(value)
                }
            }
            Ok(outputs)
        })
    }
}

impl Program {
    /// The rule maps (primals..., input directions...) to output tangents.
    pub fn custom_jvp(&self, rule: &Program) -> Result<Self> {
        self.custom(rule, Mode::Jvp)
    }
    /// The rule maps (primals..., output seeds...) to input cotangents.
    pub fn custom_vjp(&self, rule: &Program, supports_higher_order: bool) -> Result<Self> {
        self.custom(
            rule,
            Mode::Vjp {
                higher: supports_higher_order,
            },
        )
    }
    fn custom(&self, rule: &Program, mode: Mode) -> Result<Self> {
        self.validate()?;
        rule.validate()?;
        let n = self.inputs.len();
        let outputs = self.output_specs();
        let (directions, results) = if matches!(mode, Mode::Jvp) {
            (&self.inputs, &outputs)
        } else {
            (&outputs, &self.inputs)
        };
        if n == 0
            || outputs.is_empty()
            || !rule.inputs.iter().eq(self.inputs.iter().chain(directions))
            || &rule.output_specs() != results
        {
            return Err(invalid(
                "custom",
                0,
                "expected primals then directions or seeds with matching result signatures",
            ));
        }
        let rule = rule.pruned();
        homogeneous(&rule, n)?;
        let mut steps = self.steps.clone();
        let mut roots = Vec::new();
        for (index, &root) in self.outputs.iter().enumerate() {
            let spec = self.spec(root).clone();
            let custom = CustomDerivative::new(mode, spec.clone(), rule.clone(), index, n)?;
            roots.push(n + steps.len());
            steps.push(Instruction {
                op: Primitive::Custom(custom),
                args: std::iter::once(root).chain(0..n).collect(),
                spec,
            });
        }
        let result = Program::new(self.inputs.clone(), steps, roots);
        result.validate()?;
        Ok(result)
    }
}

impl Draft {
    // Rebind local tangent IDs and coefficient slots to this invocation.
    // Missing operands stay symbolic, so no multiply by a dense zero is needed.
    pub(super) fn embed(
        &mut self,
        map: &VerifiedLinearProgram,
        inputs: &[Option<TangentId>],
        captures: &[ResidualId],
    ) -> Result<Vec<Option<TangentId>>> {
        if inputs.len() != map.inputs().len() || captures.len() != map.residual_specs().len() {
            return Err(invalid("custom", 0, "incorrect block signature"));
        }
        let mut ids = inputs.to_vec();
        for op in &map.0.body.ops {
            let value = match op {
                LinearOp::Zero(_) => None,
                LinearOp::Add(a, b) => {
                    let mut v = ids[a.1];
                    if let Some(y) = ids[b.1] {
                        self.add(&mut v, y)?
                    }
                    v
                }
                LinearOp::Apply(action, x) => ids[x.1]
                    .map(|id| self.apply(action.map(|r| captures[r.1]), id))
                    .transpose()?,
                LinearOp::Matrix(matrix, x) => ids[x.1]
                    .map(|id| {
                        let mut m = *matrix;
                        m.factor = captures[m.factor.1];
                        self.push(LinearOp::Matrix(m, id))
                    })
                    .transpose()?,
                LinearOp::Replay(..) | LinearOp::Branch(..) => {
                    return Err(invalid("custom", 0, "branch in custom derivative"));
                }
            };
            ids.push(value);
        }
        Ok(map.0.outputs.iter().map(|id| ids[id.1]).collect())
    }

    pub(super) fn frozen_custom(
        &mut self,
        rule: &crate::autograd::custom::CustomRule,
        ds: &[Option<TangentId>],
        residuals: &mut Vec<Tensor>,
        output: &crate::Shape,
    ) -> Result<Option<TangentId>> {
        use super::{Action, index::IndexAction};
        use crate::autograd::custom::FrozenRule;
        use crate::{DType, Device};
        let range = |start: usize, size: usize| {
            let index = |n| i64::try_from(n).map_err(|_| crate::Error::ShapeElementCountOverflow);
            Tensor::arange(index(start)?, index(start + size)?, &Device::Cpu)
        };
        if ds.iter().all(Option::is_none) {
            return Ok(None);
        }
        match rule.freeze()? {
            FrozenRule::Map(map) => {
                let captures = map
                    .residuals()
                    .iter()
                    .map(|t| {
                        residuals.push(t.clone());
                        self.residual(TensorSpec::of(t))
                    })
                    .collect::<Vec<_>>();
                let ys = self.embed(map.program(), ds, &captures)?;
                if let [single] = ys.as_slice() {
                    return Ok(*single);
                }
                let mut offset = 0;
                let mut total = None;
                for (y, s) in ys.into_iter().zip(map.program().output_specs()) {
                    let n = s.shape.elem_count();
                    if let Some(mut y) = y {
                        if s.dtype != DType::F64 {
                            y = self.apply(Action::Cast(s.dtype, DType::F64), y)?
                        }
                        let flat = self.apply(Action::Reshape(n.into()), y)?;
                        let placement = IndexAction::placement(output, &range(offset, n)?, 0)?;
                        let part = self.apply(Action::Index(placement), flat)?;
                        self.add(&mut total, part)?;
                    }
                    offset += n;
                }
                Ok(total)
            }
            FrozenRule::Segment {
                offset,
                total,
                shape,
                dtype,
            } => {
                let index =
                    IndexAction::new(&total.into(), &range(offset, shape.elem_count())?, 0, true)?;
                let part = self.apply(Action::Index(index), ds[0].expect("active segment"))?;
                let mut y = self.apply(Action::Reshape(shape), part)?;
                if dtype != DType::F64 {
                    y = self.apply(Action::Cast(DType::F64, dtype), y)?
                }
                Ok(Some(y))
            }
            FrozenRule::Cast(from, to) => self
                .apply(Action::Cast(from, to), ds[0].expect("active cast"))
                .map(Some),
        }
    }

    pub(super) fn custom(
        &mut self,
        c: &CustomDerivative,
        step: &Instruction,
        primal: &mut Program,
        ds: &[Option<TangentId>],
        mut save: impl FnMut(&mut Self, usize, &TensorSpec) -> ResidualId,
    ) -> Result<Option<TangentId>> {
        c.allow(false)?;
        let mut total = None;
        for (pos, &d) in ds[1..].iter().enumerate() {
            let Some(d) = d else { continue };
            let block = &c.0.blocks[pos];
            let mut slots = step.args[1..].to_vec();
            for s in &block.coefficients.steps {
                slots.push(primal.inputs.len() + primal.steps.len());
                primal.steps.push(Instruction {
                    op: s.op.clone(),
                    spec: s.spec.clone(),
                    args: s.args.iter().map(|&i| slots[i]).collect(),
                });
            }
            let captures = block
                .coefficients
                .outputs
                .iter()
                .map(|&out| {
                    let id = slots[out];
                    save(self, id, primal.spec(id))
                })
                .collect::<Vec<_>>();
            if let Some(y) = self.embed(&block.push, &[Some(d)], &captures)?[0] {
                self.add(&mut total, y)?
            }
        }
        Ok(total)
    }
}

impl Expr {
    /// Materialize a typed additive identity independent of the input value.
    pub fn zeros_like(&self) -> Result<Expr> {
        self.scalar(0.)?.broadcast_as(&self.spec().shape)
    }
    pub fn ones_like(&self) -> Result<Expr> {
        self.scalar(1.)?.broadcast_as(&self.spec().shape)
    }
}
