//! Lower closed subprograms into the current StableHLO module. Status is
//! carried through the selected branch and through completed iterations.

use crate::ir::control::{Control, Region, RegionPrimitive};
use crate::ir::hlo::*;

impl Lower<'_> {
    fn nested(
        &mut self,
        r: &Region,
        inputs: &[Value],
        target: LoweringContext,
    ) -> Result<Vec<Value>> {
        let p = &r.program;
        let shapes = p
            .specs
            .iter()
            .map(|s| view::dims(s.dims()))
            .collect::<Result<Vec<_>>>()?;
        let types = p
            .specs
            .iter()
            .zip(&shapes)
            .map(|(s, d)| tensor(self.ctx, d, element(s.dtype)))
            .collect::<Vec<_>>();
        let mut slots = vec![None; types.len()];
        for (v, &x) in slots.iter_mut().zip(inputs) {
            *v = Some(x);
        }
        p.emit_steps(self, target, &shapes, &types, &mut slots)
    }
    fn merge_status(&mut self, code: Value) -> Result<()> {
        self.status = Some(if let Some(old) = self.status {
            let ty = code.get_type(self.ctx);
            let zero = self.splat(ty, 0);
            let ok = self.cmp(old, zero, DType::I32, Dir::Eq)?;
            emit!(self, SelectOp, ok, code, old, ty)
        } else {
            code
        });
        Ok(())
    }
    pub(super) fn control(
        &mut self,
        c: &Control,
        args: &[Value],
        target: LoweringContext,
    ) -> Result<Vec<Value>> {
        let (carry, a, b) = c.split(args);
        let status_ty = tensor(self.ctx, &[], ElementType::I32);
        let zero = self.splat(status_ty, 0);
        if matches!(c.kind, RegionPrimitive::Cond) {
            let pred = self.mask(carry[0], &[], &[])?;
            let mut types =
                c.a.signature
                    .outputs
                    .iter()
                    .map(|s| Ok(tensor(self.ctx, &view::dims(s.dims())?, element(s.dtype))))
                    .collect::<Result<Vec<_>>>()?;
            let n = types.len();
            types.push(status_ty);
            let op = IfOp::new(self.ctx, pred, types);
            let mut checked = false;
            for (region, plan, xs) in [
                (op.true_region(self.ctx), &c.a, a),
                (op.false_region(self.ctx), &c.b, b),
            ] {
                let block = BasicBlock::new(self.ctx, None, vec![]);
                block.insert_at_back(region, self.ctx);
                let mut inner = Lower {
                    ctx: self.ctx,
                    block,
                    status: None,
                };
                let mut out = inner.nested(plan, xs, target)?;
                checked |= inner.status.is_some();
                out.push(inner.status.unwrap_or(zero));
                ReturnOp::new_many(self.ctx, out)
                    .get_operation()
                    .insert_at_back(block, self.ctx);
            }
            let ptr = op.get_operation();
            ptr.insert_at_back(self.block, self.ctx);
            if checked {
                let status = ptr.deref(self.ctx).get_result(n);
                self.merge_status(status)?;
            }
            return Ok((0..n).map(|i| ptr.deref(self.ctx).get_result(i)).collect());
        }
        // A single static group has no back edge, including a fully
        // unrolled scan. Emit it in the enclosing status scope.
        if matches!(c.kind, RegionPrimitive::Scan { length: 1 }) {
            return self.nested(&c.b, &[carry, b].concat(), target);
        }
        // Evaluate the condition before entry and after each update. This lets
        // a checked predicate return its error even on the final false test.
        let bound = match c.kind {
            RegionPrimitive::While { max_steps } => max_steps,
            _ => None,
        };
        let n = carry.len();
        let test = self.nested(&c.a, &[carry, a].concat(), target)?[0];
        let pred = self.mask(test, &[], &[])?;
        let counter = tensor(self.ctx, &[], ElementType::I64);
        let mut init = carry.to_vec();
        init.extend([pred, self.status.unwrap_or(zero)]);
        if bound.is_some() {
            init.push(self.splat(counter, 0));
        }
        let mut checked = self.status.is_some();
        let results = self.while_op(init, |inner, v, cond| {
            let out = if cond {
                let valid = inner.cmp(v[n + 1], zero, DType::I32, Dir::Eq)?;
                let ty = valid.get_type(inner.ctx);
                let mut active = emit!(inner, AndOp, valid, v[n], ty);
                if let Some(limit) = bound {
                    let end = inner.splat(counter, limit as u64);
                    let within = inner.cmp(v[n + 2], end, DType::I64, Dir::Lt)?;
                    active = emit!(inner, AndOp, active, within, ty);
                }
                vec![active]
            } else {
                let mut next = inner.nested(&c.b, &[&v[..n], b].concat(), target)?;
                let flag = inner.nested(&c.a, &[next.as_slice(), a].concat(), target)?[0];
                let flag = inner.mask(flag, &[], &[])?;
                checked |= inner.status.is_some();
                next.extend([flag, inner.status.unwrap_or(zero)]);
                if bound.is_some() {
                    let one = inner.splat(counter, 1);
                    next.push(emit!(inner, AddOp, v[n + 2], one, counter));
                }
                next
            };
            Ok(out)
        })?;
        if checked {
            self.status = Some(results[n + 1]);
        }
        if bound.is_some() {
            let pending = results[n];
            let limit = self.splat(status_ty, rivet_pjrt::RuntimeCheck::LoopLimit as u64);
            let code = emit!(self, SelectOp, pending, limit, zero, status_ty);
            self.merge_status(code)?;
        }
        Ok(results[..n].to_vec())
    }
}
