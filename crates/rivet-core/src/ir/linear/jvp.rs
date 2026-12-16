//! Staged derivative builders operate on SSA identities and symbolic zeros.
//! The copied primal trace already contains the original instruction.
use super::{
    Action, Draft, LinearOp, Primitive, Program, ResidualId, TangentId, TensorSpec,
    build::coefficient_op, fragment::FragmentContext, nonlinear,
};
use crate::{
    Result,
    ir::LinearizeRule,
    ops::trace::{Source, Trace},
};
use std::{collections::HashMap, sync::Arc};

type JvpResult = Result<Option<TangentId>>;

/// A primal value used by multiple terms needs only one residual slot.
pub(super) struct ResidualBuilder<'a> {
    pub saved: &'a mut HashMap<usize, ResidualId>,
    pub outputs: &'a mut Vec<usize>,
}

impl ResidualBuilder<'_> {
    fn save(&mut self, draft: &mut Draft, id: usize, spec: &TensorSpec) -> ResidualId {
        *self.saved.entry(id).or_insert_with(|| {
            self.outputs.push(id);
            draft.residual(spec.clone())
        })
    }
}

pub(crate) struct JvpContext<'a> {
    pub(super) program: &'a Program,
    pub(super) step: &'a crate::ir::Definition,
    pub(super) output: usize,
    pub(super) ds: &'a [Option<TangentId>],
    pub(super) draft: &'a mut Draft,
    pub(super) primal: &'a mut crate::ir::Trace,
    pub(super) residuals: ResidualBuilder<'a>,
}

/// One active contribution to a bilinear JVP. The draft and residual
/// storage remain private to the transform.
pub(crate) struct ProductTerm<'a> {
    draft: &'a mut Draft,
    direction: TangentId,
    factor: ResidualId,
    shape: &'a crate::Shape,
}

impl ProductTerm<'_> {
    pub(crate) fn scale(self) -> Result<TangentId> {
        let d = self.draft.expand(self.direction, self.shape)?;
        self.draft.apply(Action::Scale(self.factor), d)
    }

    pub(crate) fn contract(self, factor_on_left: bool) -> Result<TangentId> {
        self.draft
            .matrix(self.direction, self.factor, factor_on_left, self.shape)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum JvpRule {
    DeviceCopy,
    Factor,
    FirstOrder,
    Zero,
    Direct,
    Bilinear,
    Diagonal,
    Guard,
    Checkpoint,
    Custom,
    Loop,
    Branch,
}

impl JvpRule {
    pub(crate) const fn check_arity(self, arity: Option<usize>) {
        let valid = match self {
            Self::Factor | Self::DeviceCopy | Self::Checkpoint => matches!(arity, Some(1)),
            Self::Bilinear | Self::Guard | Self::FirstOrder => matches!(arity, Some(2)),
            Self::Direct | Self::Diagonal => matches!(arity, Some(1..)),
            Self::Loop | Self::Branch | Self::Custom => arity.is_none(),
            Self::Zero => true,
        };
        assert!(valid, "JVP rule arity mismatch");
    }

    /// Preserve the public algorithm classification without a second
    /// independent choice in each primitive descriptor.
    pub(crate) const fn linearize(self, eval: crate::ir::AbstractEvalRule) -> LinearizeRule {
        match self {
            Self::Factor => LinearizeRule::Factor,
            Self::FirstOrder => LinearizeRule::FirstOrder,
            Self::Zero => LinearizeRule::Zero,
            Self::Bilinear if matches!(eval, crate::ir::AbstractEvalRule::Matrix) => {
                LinearizeRule::Matrix
            }
            Self::DeviceCopy | Self::Direct | Self::Bilinear => LinearizeRule::Direct,
            Self::Diagonal => LinearizeRule::Diagonal,
            Self::Guard => LinearizeRule::Guard,
            Self::Checkpoint => LinearizeRule::Checkpoint,
            Self::Custom => LinearizeRule::Custom,
            Self::Loop => LinearizeRule::Loop,
            Self::Branch => LinearizeRule::Branch,
        }
    }
}

impl JvpContext<'_> {
    pub(super) fn emit(mut self) -> JvpResult {
        match self.step.op.rule().jvp {
            JvpRule::DeviceCopy => {
                let d = self.ds[0].expect("active copy");
                let target = self.step.spec.device.clone();
                self.draft.push(LinearOp::DeviceCopy(target, d)).map(Some)
            }
            JvpRule::Factor => {
                let Primitive::Factor(f) = self.step.op else {
                    unreachable!()
                };
                let x = self.step.args[0];
                let r = self.residuals.save(self.draft, x, self.program.spec(x));
                self.draft
                    .push(LinearOp::Factor(
                        f,
                        r,
                        self.ds[0].expect("active matrix direction"),
                        false,
                    ))
                    .map(Some)
            }
            JvpRule::FirstOrder => Err(crate::ir::invalid(
                "higher derivatives of matrix kernels are unsupported",
            )),
            JvpRule::Zero => Ok(None),
            JvpRule::Bilinear => self.bilinear(),
            JvpRule::Diagonal => self.diagonal(),
            JvpRule::Guard => Ok(self.ds[1]),
            JvpRule::Checkpoint => self.checkpoint(),
            JvpRule::Custom => self.custom(),
            JvpRule::Loop => self.loop_region(),
            JvpRule::Branch => self.branch(),
            JvpRule::Direct => {
                let args = &self.step.args;
                let active = [
                    self.ds[0].is_some(),
                    self.ds.get(1).is_some_and(Option::is_some),
                ];
                let fragment = self.step.op.rule().family.fragment(FragmentContext {
                    op: &self.step.op,
                    input: self.program.spec(args[0]),
                    active,
                })?;
                self.draft
                    .append(&fragment, self.ds, &self.step.spec.shape, |b, _, &id| {
                        Ok(self.residuals.save(b, id, self.program.spec(id)))
                    })
            }
        }
    }
    fn checkpoint(self) -> JvpResult {
        let step = self.step;
        let draft = self.draft;
        let ds = self.ds;
        let mut residuals = self.residuals;
        let Primitive::Remat(p) = &step.op else {
            unreachable!("registered primitive family")
        };
        let input = step.args[0];
        let r = residuals.save(draft, input, self.program.spec(input));
        let pair = Arc::new(p.linearize_selected(&[0], true, draft.reverse)?);
        let d = ds[0].expect("live unary tangent");
        Ok(Some(draft.push(LinearOp::Replay(pair, r, d, false))?))
    }
    fn custom(self) -> JvpResult {
        let step = self.step;
        let draft = self.draft;
        let ds = self.ds;
        let mut residuals = self.residuals;
        let primal = self.primal;
        let Primitive::Custom(c) = &step.op else {
            unreachable!("registered primitive family")
        };
        draft.custom(c, step, primal, ds, |b, id, spec| {
            residuals.save(b, id, spec)
        })
    }
    fn loop_region(self) -> JvpResult {
        let step = self.step;
        let draft = self.draft;
        let ds = self.ds;
        let mut residuals = self.residuals;
        let primal = self.primal;
        let Primitive::Loop(l) = &step.op else {
            unreachable!("registered primitive family")
        };
        if l.info.input.is_some() {
            let specs = step
                .args
                .iter()
                .map(|&id| self.program.spec(id).clone())
                .collect::<Vec<_>>();
            let pair = l.expanded(&specs)?.linearize_selected(
                &(0..specs.len()).collect::<Vec<_>>(),
                true,
                draft.reverse,
            )?;
            let ids = pair.primal().append_region(primal, step.args.to_vec())?;
            let rs = ids[1..]
                .iter()
                .map(|&id| residuals.save(draft, id, primal.spec(id)))
                .collect::<Vec<_>>();
            return Ok(draft.embed(pair.linear(), ds, &rs)?.remove(0));
        }

        let mut total = None;
        let rs = step
            .args
            .iter()
            .map(|&id| residuals.save(draft, id, self.program.spec(id)))
            .collect::<Vec<_>>();
        for (i, d) in ds.iter().enumerate() {
            if i > 0 && !l.fixed() {
                break;
            }
            if l.info.counted && i == 1 {
                continue;
            }
            if let Some(d) = d {
                let call = l.linear_block(i);
                let term = draft.push(LinearOp::Loop(call, rs.clone(), *d))?;
                draft.add(&mut total, term)?;
            }
        }
        Ok(total)
    }
    fn branch(self) -> JvpResult {
        let step = self.step;
        let draft = self.draft;
        let ds = self.ds;
        let mut residuals = self.residuals;
        let primal = self.primal;
        let Primitive::Branch(region) = &step.op else {
            unreachable!("registered primitive family")
        };
        draft.selection(region, step, primal, ds, |b, id, spec| {
            residuals.save(b, id, spec)
        })
    }

    // As in JAX defbilinear, form one term per active operand. Keep
    // operand order for contractions, and never save a dead multiplier.
    fn bilinear(mut self) -> JvpResult {
        let mut total = None;
        for (pos, &direction) in self.ds.iter().enumerate() {
            let Some(d) = direction else { continue };
            let factor = self.step.args[1 - pos];
            let r = self
                .residuals
                .save(self.draft, factor, self.program.spec(factor));
            let term = self.step.op.rule().family.product_term(
                ProductTerm {
                    draft: self.draft,
                    direction: d,
                    factor: r,
                    shape: &self.step.spec.shape,
                },
                pos,
            )?;
            self.draft.add(&mut total, term)?;
        }
        Ok(total)
    }

    fn diagonal(self) -> JvpResult {
        let step = self.step;
        let draft = self.draft;
        let ds = self.ds;
        let mut residuals = self.residuals;
        let primal = self.primal;
        draft.diagonal(&step.op, ds, &step.spec.shape, |b, pos, input| {
            let mut trace = IrTrace {
                primal,
                args: &step.args,
                output: self.output,
                input,
            };
            let id = nonlinear::coefficient(&mut trace, &step.op, pos, input)?;
            Ok(residuals.save(b, id, primal.spec(id)))
        })
    }
}

/// Emit primal-side expressions without evaluating the tensor program.
struct IrTrace<'a> {
    primal: &'a mut crate::ir::Trace,
    args: &'a [usize],
    output: usize,
    input: &'a TensorSpec,
}

impl Trace for IrTrace<'_> {
    type Value = usize;
    fn read(&self, source: Source) -> Result<usize> {
        Ok(match source {
            Source::Input(j) => self.args[j],
            Source::Output => self.output,
        })
    }

    fn bind(&mut self, op: Primitive, args: &[&usize]) -> Result<usize> {
        let op = coefficient_op(op, self.input)?;
        let spec = op.infer(
            &args
                .iter()
                .map(|&&a| self.primal.spec(a))
                .collect::<Vec<_>>(),
        )?;
        let ids = args.iter().map(|&&a| a).collect::<Vec<_>>();
        self.primal.push(op, &ids, &spec)
    }
}
