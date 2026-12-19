//! Partial pivoting over an augmented matrix. Keep the graph independent
//! of the matrix order, then hand back substitution to triangular_solve.
use super::*;
use rivet_pjrt::RuntimeCheck;
impl Lower<'_> {
    pub(super) fn eliminate(
        &mut self,
        op: OpId,
        args: &[Value],
        n: i64,
        cols: i64,
        out: TypeHandle,
        d: DType,
    ) -> Result<Value> {
        let scalar = tensor(self.ctx, &[], element(d));
        let zero = self.splat(scalar, 0);
        let one = self.number(scalar, d, 1.);
        let pred = tensor(self.ctx, &[], ElementType::I1);
        let ok = self.splat(pred, 0);
        if n == 0 || cols == 0 {
            if op == Det {
                return Ok(one);
            }
            self.check(ok, &[], RuntimeCheck::SingularPivot)?;
            return Ok(self.splat(out, 0));
        }
        let square = args[0].get_type(self.ctx);
        let width = if op == Det { n } else { n + cols };
        let aug = tensor(self.ctx, &[n, width], element(d));
        let rhs = tensor(self.ctx, &[n, cols], element(d));
        let matrix = if op == Det {
            args[0]
        } else {
            let y = if op == Inv {
                let ty = tensor(self.ctx, &[n, n], ElementType::I64);
                let i = emit!(self, IotaOp, ty, 0);
                let j = emit!(self, IotaOp, ty, 1);
                let eye = self.cmp(i, j, DType::I64, Dir::Eq)?;
                emit!(self, ConvertOp, eye, rhs)
            } else {
                emit!(self, ReshapeOp, args[1], rhs)
            };
            emit!(self, ConcatenateOp, vec![args[0], y], aug, 1)
        };
        let it = tensor(self.ctx, &[], ElementType::I64);
        let start = self.splat(it, 0);
        let types = vec![it, aug, scalar, pred];
        let loop_op = WhileOp::new(self.ctx, vec![start, matrix, one, ok], types.clone());
        let cond = BasicBlock::new(self.ctx, None, types.clone());
        cond.insert_at_back(loop_op.condition_region(self.ctx), self.ctx);
        let body = BasicBlock::new(self.ctx, None, types);
        body.insert_at_back(loop_op.body_region(self.ctx), self.ctx);
        let mut c = Lower {
            block: cond,
            ctx: self.ctx,
            status: None,
        };
        let k = cond.deref(c.ctx).get_argument(0);
        let end = c.splat(it, n as u64);
        let test = c.cmp(k, end, DType::I64, Dir::Lt)?;
        ReturnOp::new(c.ctx, test)
            .get_operation()
            .insert_at_back(cond, c.ctx);
        let mut b = Lower {
            block: body,
            ctx: self.ctx,
            status: None,
        };
        let k = body.deref(b.ctx).get_argument(0);
        let a = body.deref(b.ctx).get_argument(1);
        let det = body.deref(b.ctx).get_argument(2);
        let failed = body.deref(b.ctx).get_argument(3);
        let z = b.splat(it, 0);
        let next = b.splat(it, 1);
        let next = emit!(b, AddOp, k, next, it);
        let iv = tensor(b.ctx, &[n], ElementType::I64);
        let ids = emit!(b, IotaOp, iv, 0);
        let current = emit!(b, BroadcastInDimOp, k, iv, vec![]);
        let col = tensor(b.ctx, &[n, 1], element(d));
        let vec_ty = tensor(b.ctx, &[n], element(d));
        let values = emit!(b, DynamicSliceOp, a, vec![z, k], col, vec![n, 1]);
        let values = emit!(b, ReshapeOp, values, vec_ty);
        let mag = emit!(b, AbsOp, values, vec_ty);
        let active = b.cmp(ids, current, DType::I64, Dir::Ge)?;
        let neg = b.number(vec_ty, d, -1.);
        let mag = emit!(b, SelectOp, active, mag, neg, vec_ty);
        let peak = b.reduce(mag, &[n], d, &[0], Max)?;
        let peak = emit!(b, BroadcastInDimOp, peak, vec_ty, vec![]);
        let hit = b.cmp(mag, peak, d, Dir::Eq)?;
        let nan = b.cmp(mag, mag, d, Dir::Ne)?;
        let hit = emit!(b, OrOp, hit, nan, nan.get_type(b.ctx));
        let limit = b.splat(iv, n as u64);
        let cand = emit!(b, SelectOp, hit, ids, limit, iv);
        let p = b.reduce(cand, &[n], DType::I64, &[0], Min)?;
        let row = tensor(b.ctx, &[1, width], element(d));
        let old = emit!(b, DynamicSliceOp, a, vec![k, z], row, vec![1, width]);
        let new = emit!(b, DynamicSliceOp, a, vec![p, z], row, vec![1, width]);
        let a = emit!(b, DynamicUpdateSliceOp, a, old, vec![p, z], aug);
        let a = emit!(b, DynamicUpdateSliceOp, a, new, vec![k, z], aug);
        let cell = tensor(b.ctx, &[1, 1], element(d));
        let pivot = emit!(b, DynamicSliceOp, new, vec![z, k], cell, vec![1, 1]);
        let pivot = emit!(b, ReshapeOp, pivot, scalar);
        let zero_b = b.splat(scalar, 0);
        let bad = b.cmp(pivot, zero_b, d, Dir::Eq)?;
        let failed = emit!(b, OrOp, failed, bad, pred);
        let swapped = b.cmp(k, p, DType::I64, Dir::Ne)?;
        let negative = emit!(b, NegateOp, pivot, scalar);
        let signed = emit!(b, SelectOp, swapped, negative, pivot, scalar);
        let det = emit!(b, MultiplyOp, det, signed, scalar);
        let one_b = b.number(scalar, d, 1.);
        let safe = emit!(b, SelectOp, bad, one_b, pivot, scalar);
        let safe = emit!(b, BroadcastInDimOp, safe, col, vec![]);
        let values = emit!(b, DynamicSliceOp, a, vec![z, k], col, vec![n, 1]);
        let factors = emit!(b, DivideOp, values, safe, col);
        let factors = emit!(b, BroadcastInDimOp, factors, aug, vec![0, 1]);
        let row = emit!(b, BroadcastInDimOp, new, aug, vec![0, 1]);
        let update = emit!(b, MultiplyOp, factors, row, aug);
        let reduced = emit!(b, SubtractOp, a, update, aug);
        let below = b.cmp(ids, current, DType::I64, Dir::Gt)?;
        let mask = tensor(b.ctx, &[n, width], ElementType::I1);
        let below = emit!(b, BroadcastInDimOp, below, mask, vec![0]);
        let a = emit!(b, SelectOp, below, reduced, a, aug);
        ReturnOp::new_many(b.ctx, vec![next, a, det, failed])
            .get_operation()
            .insert_at_back(body, b.ctx);
        let ptr = loop_op.get_operation();
        ptr.insert_at_back(self.block, self.ctx);
        let result = ptr.deref(self.ctx).get_result(1);
        let det = ptr.deref(self.ctx).get_result(2);
        let singular = ptr.deref(self.ctx).get_result(3);
        if op == Det {
            return Ok(emit!(self, SelectOp, singular, zero, det, scalar));
        }
        self.check(singular, &[], RuntimeCheck::SingularPivot)?;
        let upper = emit!(
            self,
            SliceOp,
            result,
            square,
            vec![0, 0],
            vec![n as u64, n as u64],
            vec![1, 1]
        );
        let y = emit!(
            self,
            SliceOp,
            result,
            rhs,
            vec![0, n as u64],
            vec![n as u64, width as u64],
            vec![1, 1]
        );
        let sol = emit!(
            self,
            TriangularSolveOp,
            upper,
            y,
            rhs,
            TriangularSolveOptions {
                left_side: true,
                lower: false,
                unit_diagonal: false,
                transpose: TransposeMode::None
            }
        );
        Ok(emit!(self, ReshapeOp, sol, out))
    }
}
