//! Staged derivative builders operate on SSA identities and symbolic zeros.
//! The copied primal trace already contains the original instruction.
use super::{
    Action, Draft, LinearOp, Primitive, Program, ResidualId, TangentId, TensorSpec,
    build::coefficient_op,
    fragment::{Fragment, FragmentContext},
    nonlinear::{self, Source},
};
use crate::Result;
use std::{collections::HashMap, sync::Arc};

#[derive(Clone, Copy)]
pub(crate) struct PrimalId(usize);

pub(crate) type JvpResult = Result<Option<TangentId>>;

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

#[derive(Debug, Clone, Copy)]
pub(crate) enum JvpRule {
    Direct(fn(FragmentContext<'_>) -> Result<Fragment<usize>>),
    Emit(fn(JvpContext<'_>) -> JvpResult),
}

impl JvpContext<'_> {
    pub(super) fn emit(mut self) -> JvpResult {
        match self.step.op.rule().jvp {
            JvpRule::Emit(build) => build(self),
            JvpRule::Direct(build) => {
                let args = &self.step.args;
                let active = [
                    self.ds[0].is_some(),
                    self.ds.get(1).is_some_and(Option::is_some),
                ];
                let fragment = build(FragmentContext {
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
    pub(crate) fn guard(self) -> JvpResult {
        Ok(self.ds[1])
    }
    pub(crate) fn checkpoint(self) -> JvpResult {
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
    pub(crate) fn custom(self) -> JvpResult {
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
    pub(crate) fn loop_region(self) -> JvpResult {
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
    pub(crate) fn branch(self) -> JvpResult {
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
    pub(crate) fn binary_inputs(&self) -> [(PrimalId, Option<TangentId>); 2] {
        std::array::from_fn(|i| (PrimalId(self.step.args[i]), self.ds[i]))
    }

    pub(crate) fn mul_tangent(&mut self, d: Option<TangentId>, factor: PrimalId) -> JvpResult {
        let Some(d) = d else { return Ok(None) };
        let d = self.draft.expand(d, &self.step.spec.shape)?;
        let r = self
            .residuals
            .save(self.draft, factor.0, self.program.spec(factor.0));
        self.draft.apply(Action::Scale(r), d).map(Some)
    }

    pub(crate) fn matmul_tangent(
        &mut self,
        d: Option<TangentId>,
        factor: PrimalId,
        left: bool,
    ) -> JvpResult {
        let Some(d) = d else { return Ok(None) };
        let r = self
            .residuals
            .save(self.draft, factor.0, self.program.spec(factor.0));
        self.draft
            .matrix(d, r, left, &self.step.spec.shape)
            .map(Some)
    }

    pub(crate) fn add_tangents(
        &mut self,
        mut lhs: Option<TangentId>,
        rhs: Option<TangentId>,
    ) -> JvpResult {
        if let Some(rhs) = rhs {
            self.draft.add(&mut lhs, rhs)?;
        }
        Ok(lhs)
    }

    pub(crate) fn diagonal(self) -> JvpResult {
        let step = self.step;
        let draft = self.draft;
        let ds = self.ds;
        let mut residuals = self.residuals;
        let primal = self.primal;
        draft.diagonal(&step.op, ds, &step.spec.shape, |b, pos, input| {
            let id = nonlinear::coefficient(
                &step.op,
                pos,
                input,
                |src| {
                    Ok(match src {
                        Source::Input(j) => step.args[j],
                        Source::Output => self.output,
                    })
                },
                |op, args| {
                    let op = coefficient_op(op, input)?;
                    let spec =
                        op.infer(&args.iter().map(|&&a| primal.spec(a)).collect::<Vec<_>>())?;
                    let ids = args.iter().map(|&&a| a).collect::<Vec<_>>();
                    primal.push(op, &ids, &spec)
                },
            )?;
            Ok(residuals.save(b, id, primal.spec(id)))
        })
    }
}
