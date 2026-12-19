//! Explicit SplitMix64 state. Uniform and normal draws address the stream
//! directly. Unbiased integer sampling and shuffling need data-dependent
//! loops to consume exactly the same words as Generator.
use super::*;
use crate::tensor::random::STEP;
mod multinomial;

impl LoweringCall<'_, '_> {
    pub(crate) fn sample(self) -> Result<()> {
        let b = &mut *self.b;
        let slot = self.step.results.start;
        let shape = &self.shapes[slot];
        let n = shape.iter().product::<i64>();
        let d = self.specs[slot].dtype;
        let state = self.args[0];
        let out = self.types[slot];
        let (draw, next) = match self.step.params {
            OpParams::RngFloat { .. } => {
                let normal = self.step.op == OpId::RngRandn;
                let stride = if normal { 2 } else { 1 };
                let bits = if normal {
                    53
                } else {
                    Tensor::uniform_bits(d, "rand")?
                };
                let u = b.uniform_array(state, n, stride, bits);
                let draw = if normal {
                    let second = b.advance(state, 1);
                    let v = b.uniform_array(second, n, stride, 53);
                    let t = u.get_type(b.ctx);
                    let neg = emit!(b, NegateOp, u, t);
                    let log = emit!(b, LogPlusOneOp, neg, t);
                    let k = b.number(t, F64, -2.);
                    let r2 = emit!(b, MultiplyOp, k, log, t);
                    let r = emit!(b, SqrtOp, r2, t);
                    let tau = b.number(t, F64, std::f64::consts::TAU);
                    let angle = emit!(b, MultiplyOp, v, tau, t);
                    let cos = emit!(b, CosineOp, angle, t);
                    emit!(b, MultiplyOp, r, cos, t)
                } else {
                    u
                };
                let t = tensor(b.ctx, &[n], element(d));
                let draw = emit!(b, ConvertOp, draw, t);
                (
                    emit!(b, ReshapeOp, draw, out),
                    b.advance(state, n as u64 * stride),
                )
            }
            OpParams::RngInteger { low, high, .. } => {
                let width = Tensor::randint_width(low, high, d)?;
                let (draw, next) = b.integer_samples(state, n, Some(width))?;
                let t = draw.get_type(b.ctx);
                let low = b.splat(t, low as u64);
                let draw = emit!(b, AddOp, draw, low, t);
                let t = tensor(b.ctx, &[n], element(d));
                let draw = emit!(b, ConvertOp, draw, t);
                (emit!(b, ReshapeOp, draw, out), next)
            }
            OpParams::Count(_) => b.integer_samples(state, n, None)?,
            OpParams::Multinomial {
                samples,
                replacement,
            } => {
                let weights = self.args[1];
                let input = &self.shapes[self.step.inputs[1]];
                let weights = b.wide(weights, input);
                let k = *input
                    .last()
                    .ok_or_else(|| invalid("expected class dimension"))?;
                let rows = input[..input.len() - 1].iter().product::<i64>();
                if samples == 0 || rows == 0 {
                    (b.splat(out, 0), state)
                } else {
                    let (draw, next) =
                        b.multinomial(state, weights, rows, k, samples as i64, replacement)?;
                    (emit!(b, ReshapeOp, draw, out), next)
                }
            }
            _ => return Err(invalid("expected sampling parameters")),
        };
        self.finish(draw, Some(next))
    }
}

impl Lower<'_> {
    fn advance(&mut self, state: Value, n: u64) -> Value {
        let t = state.get_type(self.ctx);
        let delta = self.splat(t, n.wrapping_mul(STEP));
        emit!(self, AddOp, state, delta, t)
    }
    fn mix_word(&mut self, mut x: Value) -> Value {
        let t = x.get_type(self.ctx);
        for (shift, m) in [(30, 0xbf58476d1ce4e5b9), (27, 0x94d049bb133111eb), (31, 1)] {
            let k = self.splat(t, shift);
            let y = emit!(self, ShiftRightLogicalOp, x, k, t);
            x = emit!(self, XorOp, x, y, t);
            if m != 1 {
                let m = self.splat(t, m);
                x = emit!(self, MultiplyOp, x, m, t);
            }
        }
        x
    }
    fn words(&mut self, state: Value, n: i64, stride: u64) -> Value {
        let t = tensor(self.ctx, &[n], element(I64));
        let ids = emit!(self, IotaOp, t, 0);
        let step = self.splat(t, STEP.wrapping_mul(stride));
        let offsets = emit!(self, MultiplyOp, ids, step, t);
        let first = self.advance(state, 1);
        let base = emit!(self, BroadcastInDimOp, first, t, vec![]);
        let keys = emit!(self, AddOp, base, offsets, t);
        self.mix_word(keys)
    }
    fn as_uniform(&mut self, words: Value, shape: &[i64], bits: u32) -> Value {
        let t = words.get_type(self.ctx);
        let shift = self.splat(t, 64 - u64::from(bits));
        let top = emit!(self, ShiftRightLogicalOp, words, shift, t);
        let x = self.wide(top, shape);
        let ft = x.get_type(self.ctx);
        let scale = self.number(ft, F64, 2f64.powi(-(bits as i32)));
        emit!(self, MultiplyOp, x, scale, ft)
    }
    fn uniform_array(&mut self, state: Value, n: i64, stride: u64, bits: u32) -> Value {
        let words = self.words(state, n, stride);
        self.as_uniform(words, &[n], bits)
    }

    fn integer_samples(
        &mut self,
        state: Value,
        n: i64,
        width: Option<u64>,
    ) -> Result<(Value, Value)> {
        let t = tensor(self.ctx, &[n], element(I64));
        if let Some(w) = width
            && (w == 0 || w.is_power_of_two())
        {
            let words = self.words(state, n, 1);
            let mask = self.splat(t, w.wrapping_sub(1));
            return Ok((
                emit!(self, AndOp, words, mask, t),
                self.advance(state, n as u64),
            ));
        }
        let data = if width.is_some() {
            self.splat(t, 0)
        } else {
            emit!(self, IotaOp, t, 0)
        };
        if n == 0 || (width.is_none() && n == 1) {
            return Ok((data, state));
        }
        let scalar = state.get_type(self.ctx);
        let count = self.splat(scalar, n as u64);
        // Carry (remaining, state, buffer). A rejected word advances only
        // the RNG. Successful iterations fill a slot or swap a pair.
        let op = WhileOp::new(self.ctx, vec![count, state, data], vec![scalar, scalar, t]);
        let min = u64::from(width.is_none());
        for condition in [true, false] {
            let region = if condition {
                op.condition_region(self.ctx)
            } else {
                op.body_region(self.ctx)
            };
            let block = BasicBlock::new(self.ctx, None, vec![scalar, scalar, t]);
            block.insert_at_back(region, self.ctx);
            let [remaining, seed, buf] = [0, 1, 2].map(|i| block.deref(self.ctx).get_argument(i));
            let mut b = Lower {
                ctx: self.ctx,
                block,
                status: None,
            };
            let results = if condition {
                let limit = b.splat(scalar, min);
                vec![b.cmp(remaining, limit, I64, Dir::Gt)?]
            } else {
                let seed = b.advance(seed, 1);
                let word = b.mix_word(seed);
                let unsigned = tensor(b.ctx, &[], ElementType::Ui64);
                let r = emit!(b, BitcastConvertOp, word, unsigned);
                let w = if let Some(w) = width {
                    b.splat(unsigned, w)
                } else {
                    emit!(b, BitcastConvertOp, remaining, unsigned)
                };
                let zero = b.splat(unsigned, 0);
                let neg = emit!(b, SubtractOp, zero, w, unsigned);
                let threshold = emit!(b, RemainderOp, neg, w, unsigned);
                let ok = b.cmp(r, threshold, DType::U32, Dir::Ge)?;
                let j = emit!(b, RemainderOp, r, w, unsigned);
                let j = emit!(b, BitcastConvertOp, j, scalar);
                let one = b.splat(scalar, 1);
                let i = emit!(b, SubtractOp, remaining, one, scalar);
                let slot = tensor(b.ctx, &[1], element(I64));
                let data = if width.is_some() {
                    let n = b.splat(scalar, n as u64);
                    let index = emit!(b, SubtractOp, n, remaining, scalar);
                    let value = emit!(b, ReshapeOp, j, slot);
                    emit!(b, DynamicUpdateSliceOp, buf, value, vec![index], t)
                } else {
                    let a = emit!(b, DynamicSliceOp, buf, vec![i], slot, vec![1]);
                    let c = emit!(b, DynamicSliceOp, buf, vec![j], slot, vec![1]);
                    let dst = emit!(b, DynamicUpdateSliceOp, buf, c, vec![i], t);
                    let dest = emit!(b, SelectOp, ok, j, i, scalar);
                    emit!(b, DynamicUpdateSliceOp, dst, a, vec![dest], t)
                };
                vec![emit!(b, SelectOp, ok, i, remaining, scalar), seed, data]
            };
            ReturnOp::new_many(self.ctx, results)
                .get_operation()
                .insert_at_back(block, self.ctx);
        }
        let ptr = op.get_operation();
        ptr.insert_at_back(self.block, self.ctx);
        let ir = ptr.deref(self.ctx);
        Ok((ir.get_result(2), ir.get_result(1)))
    }
}
