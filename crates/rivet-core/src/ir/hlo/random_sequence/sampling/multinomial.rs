use crate::ir::hlo::random_sequence::sampling::*;

impl Lower<'_> {
    pub(super) fn multinomial(
        &mut self,
        state: Value,
        input: Value,
        rows: i64,
        k: i64,
        n: i64,
        replacement: bool,
    ) -> Result<(Value, Value)> {
        let shape = [rows, k];
        let len = k * rows;
        let out = [rows, n];
        let row = tensor(self.ctx, &[rows], element(I64));
        let target = tensor(self.ctx, &out, element(I64));
        let it = tensor(self.ctx, &shape, element(I64));
        let t = tensor(self.ctx, &shape, element(F64));
        let scalar = state.get_type(self.ctx);
        let w = emit!(self, ReshapeOp, input, t);
        let zero = self.splat(t, 0);
        let pos = self.cmp(w, zero, F64, Dir::Gt)?;
        self.valid_range(w, &shape, 0., f64::MAX, false, RuntimeCheck::InvalidWeight)?;
        let flags = emit!(self, ConvertOp, pos, it);
        let counts = self.reduce(flags, &shape, I64, &[1], OpId::Sum)?;
        let required = self.splat(row, if replacement { 1 } else { n as u64 });
        let bad = self.cmp(counts, required, I64, Dir::Lt)?;
        self.check(bad, &[rows], RuntimeCheck::InsufficientWeight)?;
        if k == 0 || (!replacement && k < n) {
            return Ok((self.splat(target, 0), state));
        }
        if !replacement {
            // Positive entries alone consume random words, even across row
            // boundaries. Use an inclusive rank to address this compact stream.
            let flat = tensor(self.ctx, &[len], element(I64));
            let flags = emit!(self, ReshapeOp, flags, flat);
            let rank = self.prefix_sum(flags, len);
            let rank = emit!(self, ReshapeOp, rank, it);
            let step = self.splat(it, STEP);
            let offset = emit!(self, MultiplyOp, rank, step, it);
            let base = emit!(self, BroadcastInDimOp, state, it, vec![]);
            let keys = emit!(self, AddOp, base, offset, it);
            let words = self.mix_word(keys);
            let u = self.as_uniform(words, &shape, 52);
            let half = self.number(t, F64, f64::EPSILON / 2.);
            let u = emit!(self, AddOp, u, half, t);
            let log = emit!(self, LogOp, u, t);
            let exp = emit!(self, NegateOp, log, t);
            let log = emit!(self, LogOp, exp, t);
            let lw = emit!(self, LogOp, w, t);
            let score = emit!(self, SubtractOp, log, lw, t);
            let inf = self.number(t, F64, f64::INFINITY);
            let score = emit!(self, SelectOp, pos, score, inf, t);
            let (_, ids) = self.stable_sort(score, &shape, F64, 1, false)?;
            let draw = self.range(ids, &shape, 1, 0, n, I64);
            let total = self.reduce(counts, &[rows], I64, &[0], OpId::Sum)?;
            let step = self.splat(scalar, STEP);
            let delta = emit!(self, MultiplyOp, total, step, scalar);
            return Ok((draw, emit!(self, AddOp, state, delta, scalar)));
        }
        // Normalize to avoid overflow, then binary search each row's CDF.
        let max = self.reduce(w, &shape, F64, &[1], OpId::Max)?;
        let scale = emit!(self, BroadcastInDimOp, max, t, vec![0]);
        let mut cdf = emit!(self, DivideOp, w, scale, t);
        let mut stride = 1;
        while stride < k {
            let head = self.range(cdf, &shape, 1, 0, stride, F64);
            let a = self.range(cdf, &shape, 1, 0, k - stride, F64);
            let b = self.range(cdf, &shape, 1, stride, k, F64);
            let sum = emit!(self, AddOp, a, b, a.get_type(self.ctx));
            cdf = emit!(self, ConcatenateOp, vec![head, sum], t, 1);
            stride *= 2;
        }
        let total = self.range(cdf, &shape, 1, k - 1, k, F64);
        let ft = tensor(self.ctx, &out, element(F64));
        let total = emit!(self, BroadcastInDimOp, total, ft, vec![0, 1]);
        let count = rows * n;
        let u = self.uniform_array(state, &[count], 1, 53);
        let u = emit!(self, ReshapeOp, u, ft);
        let draw = emit!(self, MultiplyOp, u, total, ft);
        let batch = emit!(self, IotaOp, target, 0);
        let width = self.splat(target, k as u64);
        let base = emit!(self, MultiplyOp, batch, width, target);
        let mut lo = self.splat(target, 0);
        let mut hi = self.splat(target, (k - 1) as u64);
        let one = self.splat(target, 1);
        for _ in 0..(k as u64).ilog2() + 1 {
            let sum = emit!(self, AddOp, lo, hi, target);
            let mid = emit!(self, ShiftRightLogicalOp, sum, one, target);
            let index = emit!(self, AddOp, mid, base, target);
            let val = self.flat_gather(cdf, len, index, &out, F64);
            let more = self.cmp(val, draw, F64, Dir::Le)?;
            let next = emit!(self, AddOp, mid, one, target);
            let next = emit!(self, MinimumOp, next, hi, target);
            lo = emit!(self, SelectOp, more, next, lo, target);
            hi = emit!(self, SelectOp, more, hi, mid, target);
        }
        Ok((lo, self.advance(state, count as u64)))
    }
}
