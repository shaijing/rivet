//! Explicit SplitMix64 state. Uniform and normal draws address the stream
//! directly. Unbiased integer sampling and shuffling need data-dependent
//! loops to consume exactly the same words as Generator.

use crate::ir::hlo::random_sequence::*;
use crate::tensor::random::STEP;

mod multinomial;

impl LoweringCall<'_, '_> {
    pub(crate) fn rng_mix(self) -> Result<()> {
        let mixed = self.b.mix_word(self.args[0]);
        self.finish(mixed, None)
    }

    pub(crate) fn sample(self) -> Result<()> {
        let b = &mut *self.b;
        let slot = self.step.results.start;
        let shape = &self.shapes[slot];
        let prefix = &self.shapes[self.step.inputs[0]];
        let n = shape[prefix.len()..].iter().product::<i64>();
        let mut flat = prefix.clone();
        flat.push(n);
        let d = self.specs[slot].dtype;
        let state = self.args[0];
        let out = self.types[slot];
        if prefix.contains(&0) || n == 0 {
            let empty = b.splat(out, 0);
            return self.finish(empty, Some(state));
        }
        let (draw, next) = match self.step.params {
            OpParams::RngFloat { .. } => {
                let normal = self.step.op == OpId::RngRandn;
                let stride = if normal { 2 } else { 1 };
                let bits = if normal {
                    53
                } else {
                    Tensor::uniform_bits(d, "rand")?
                };
                let u = b.uniform_array(state, &flat, stride, bits);
                let draw = if normal {
                    let second = b.advance(state, 1);
                    let v = b.uniform_array(second, &flat, stride, 53);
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
                let t = tensor(b.ctx, &flat, element(d));
                let draw = emit!(b, ConvertOp, draw, t);
                (
                    emit!(b, ReshapeOp, draw, out),
                    b.advance(state, n as u64 * stride),
                )
            }
            OpParams::RngInteger { low, high, .. } => {
                let width = Tensor::randint_width(low, high, d)?;
                let (draw, next) = if width == 0 || width.is_power_of_two() {
                    let words = b.words(state, &flat, 1);
                    let t = words.get_type(b.ctx);
                    let mask = b.splat(t, width.wrapping_sub(1));
                    (emit!(b, AndOp, words, mask, t), b.advance(state, n as u64))
                } else if self.lowering.target == LoweringTarget::Cuda && !prefix.is_empty() {
                    b.parallel_integers(state, &flat, width)?
                } else {
                    b.map_states(state, prefix, n, |b, seed, _| {
                        b.integer_samples(seed, n, Some(width))
                    })?
                };
                let t = draw.get_type(b.ctx);
                let low = b.splat(t, low as u64);
                let draw = emit!(b, AddOp, draw, low, t);
                let t = tensor(b.ctx, &flat, element(d));
                let draw = emit!(b, ConvertOp, draw, t);
                (emit!(b, ReshapeOp, draw, out), next)
            }
            OpParams::Count(_) => b.map_states(state, prefix, n, |b, seed, _| {
                b.integer_samples(seed, n, None)
            })?,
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
                let rows = input[prefix.len()..input.len() - 1].iter().product::<i64>();
                let lanes = prefix.iter().product::<i64>();
                let wt = tensor(b.ctx, &[lanes, rows * k], element(F64));
                let weights = emit!(b, ReshapeOp, weights, wt);
                let (draw, next) = b.map_states(state, prefix, n, |b, seed, i| {
                    let w = if let Some(i) = i {
                        let zero = b.splat(i.get_type(b.ctx), 0);
                        let t = tensor(b.ctx, &[1, rows * k], element(F64));
                        emit!(
                            b,
                            DynamicSliceOp,
                            weights,
                            vec![i, zero],
                            t,
                            vec![1, rows * k]
                        )
                    } else {
                        weights
                    };
                    b.multinomial(seed, w, rows, k, samples as i64, replacement)
                })?;
                (emit!(b, ReshapeOp, draw, out), next)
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
    fn words(&mut self, state: Value, shape: &[i64], stride: u64) -> Value {
        let t = tensor(self.ctx, shape, element(I64));
        let axis = shape.len() - 1;
        let ids = emit!(self, IotaOp, t, axis);
        let step = self.splat(t, STEP.wrapping_mul(stride));
        let offsets = emit!(self, MultiplyOp, ids, step, t);
        let first = self.advance(state, 1);
        let base = emit!(self, BroadcastInDimOp, first, t, (0..axis).collect());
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
    fn uniform_array(&mut self, state: Value, shape: &[i64], stride: u64, bits: u32) -> Value {
        let words = self.words(state, shape, stride);
        self.as_uniform(words, shape, bits)
    }

    // SplitMix64 traverses distinct states (odd STEP) and mix_word is a
    // permutation (xor-shifts and odd multipliers). Only r = 2^64 % width
    // words in the entire period are rejected. Thus n+r consecutive words
    // always suffice. For short draws this avoids polling a GPU while
    // predicate on the host, including the two coordinates of an image crop.
    fn bounded_integers(
        &mut self,
        state: Value,
        shape: &[i64],
        width: u64,
        r: u64,
    ) -> Result<(Value, Value)> {
        let axis = shape.len() - 1;
        let n = shape[axis] as usize;
        let row = state.get_type(self.ctx);
        let unsigned = tensor(self.ctx, &shape[..axis], ElementType::Ui64);
        let threshold = self.splat(unsigned, r);
        // Scan backwards, prepending each accepted word and its corresponding
        // stream position. The state after the nth accepted word is returned.
        let mut slots = vec![(state, state); n];
        for offset in (1..=n as u64 + r).rev() {
            let position = self.advance(state, offset);
            let word = self.mix_word(position);
            let bits = emit!(self, BitcastConvertOp, word, unsigned);
            let accept = self.cmp(bits, threshold, DType::U32, Dir::Ge)?;
            let mut incoming = (word, position);
            for slot in &mut slots {
                let old = *slot;
                *slot = (
                    emit!(self, SelectOp, accept, incoming.0, old.0, row),
                    emit!(self, SelectOp, accept, incoming.1, old.1, row),
                );
                incoming = old;
            }
        }
        let next = slots[n - 1].1;
        let mut column = shape.to_vec();
        column[axis] = 1;
        let column = tensor(self.ctx, &column, element(I64));
        let t = tensor(self.ctx, shape, element(I64));
        let mut columns = Vec::with_capacity(n);
        for (word, _) in slots {
            columns.push(emit!(self, ReshapeOp, word, column));
        }
        let words = emit!(self, ConcatenateOp, columns, t, axis);
        Ok((self.uniform_remainder(words, shape, width), next))
    }

    fn uniform_remainder(&mut self, words: Value, shape: &[i64], width: u64) -> Value {
        let unsigned = tensor(self.ctx, shape, ElementType::Ui64);
        let bits = emit!(self, BitcastConvertOp, words, unsigned);
        let w = self.splat(unsigned, width);
        let values = emit!(self, RemainderOp, bits, w, unsigned);
        emit!(self, BitcastConvertOp, values, words.get_type(self.ctx))
    }

    // Draw all streams and columns in parallel. The common path only tests
    // for rejection once. On retry, compact each row stably, then fill its
    // vacant suffix from the next words of that row's stream. No valid word
    // is skipped and the final state includes exactly the rejected draws.
    fn parallel_integers(
        &mut self,
        state: Value,
        shape: &[i64],
        width: u64,
    ) -> Result<(Value, Value)> {
        let axis = shape.len() - 1;
        let n = shape[axis] as u64;
        let r = width.wrapping_neg() % width;
        // Cap unrolled IR size. Wider distributions keep the exact loop.
        if n <= 2 && r <= 8 {
            return self.bounded_integers(state, shape, width, r);
        }
        let words = self.words(state, shape, 1);
        let end = self.advance(state, n);
        let row = state.get_type(self.ctx);
        let t = words.get_type(self.ctx);
        let unsigned = tensor(self.ctx, shape, ElementType::Ui64);
        let values = self.while_op(vec![end, words], |b, v, condition| {
            let (end, words) = (v[0], v[1]);
            let bits = emit!(b, BitcastConvertOp, words, unsigned);
            let threshold = b.splat(unsigned, r);
            let rejected = b.cmp(bits, threshold, DType::U32, Dir::Lt)?;
            let flags = emit!(b, ConvertOp, rejected, t);
            let outputs = if condition {
                let any = b.reduce(
                    flags,
                    shape,
                    I64,
                    &(0..shape.len()).collect::<Vec<_>>(),
                    OpId::Max,
                )?;
                let zero = b.splat(any.get_type(b.ctx), 0);
                vec![b.cmp(any, zero, I64, Dir::Ne)?]
            } else {
                let count = b.reduce(flags, shape, I64, &[axis], OpId::Sum)?;
                let step = b.splat(row, STEP);
                let delta = emit!(b, MultiplyOp, count, step, row);
                let next = emit!(b, AddOp, end, delta, row);
                // Align the last replacement with the updated state. Only
                // the last 'count' words will be used in each row.
                let base = b.advance(next, n.wrapping_neg());
                let fresh = b.words(base, shape, 1);
                let (mask, packed) = if n == 1 {
                    (flags, words)
                } else {
                    b.sort_pair((flags, I64), (words, I64), axis, false)?
                };
                let zero = b.splat(t, 0);
                let retry = b.cmp(mask, zero, I64, Dir::Ne)?;
                vec![next, emit!(b, SelectOp, retry, fresh, packed, t)]
            };
            Ok(outputs)
        })?;
        let (next, accepted) = (values[0], values[1]);
        Ok((self.uniform_remainder(accepted, shape, width), next))
    }

    // Variable-consumption streams cannot share a counter. Run one compiled
    // loop over the state prefix, threading runtime errors through every lane.
    fn map_states(
        &mut self,
        state: Value,
        prefix: &[i64],
        n: i64,
        mut draw: impl FnMut(&mut Lower<'_>, Value, Option<Value>) -> Result<(Value, Value)>,
    ) -> Result<(Value, Value)> {
        if prefix.is_empty() {
            return draw(self, state, None);
        }
        let lanes = prefix.iter().product::<i64>();
        let scalar = tensor(self.ctx, &[], element(I64));
        let states = tensor(self.ctx, &[lanes], element(I64));
        let data = tensor(self.ctx, &[lanes, n], element(I64));
        let status = tensor(self.ctx, &[], element(DType::I32));
        let initial = vec![
            self.splat(scalar, 0),
            emit!(self, ReshapeOp, state, states),
            self.splat(data, 0),
            self.status.unwrap_or_else(|| self.splat(status, 0)),
        ];
        let mut checked = false;
        let results = self.while_op(initial, |b, v, condition| {
            let (i, seeds, buf, previous) = (v[0], v[1], v[2], v[3]);
            if condition {
                let end = b.splat(scalar, lanes as u64);
                return Ok(vec![b.cmp(i, end, I64, Dir::Lt)?]);
            }
            let slot = tensor(b.ctx, &[1], element(I64));
            let seed = emit!(b, DynamicSliceOp, seeds, vec![i], slot, vec![1]);
            let seed = emit!(b, ReshapeOp, seed, scalar);
            let (values, next) = draw(b, seed, Some(i))?;
            let row = tensor(b.ctx, &[1, n], element(I64));
            let values = emit!(b, ReshapeOp, values, row);
            let next = emit!(b, ReshapeOp, next, slot);
            let zero = b.splat(scalar, 0);
            let one = b.splat(scalar, 1);
            checked = b.status.is_some();
            let result = if let Some(error) = b.status {
                let ok = b.splat(status, 0);
                let pass = b.cmp(previous, ok, DType::I32, Dir::Eq)?;
                emit!(b, SelectOp, pass, error, previous, status)
            } else {
                previous
            };
            let outputs = vec![
                emit!(b, AddOp, i, one, scalar),
                emit!(b, DynamicUpdateSliceOp, seeds, next, vec![i], states),
                emit!(b, DynamicUpdateSliceOp, buf, values, vec![i, zero], data),
                result,
            ];
            Ok(outputs)
        })?;
        if checked {
            self.status = Some(results[3]);
        }
        let next = results[1];
        let values = results[2];
        let mut shape = prefix.to_vec();
        shape.push(n);
        let t = tensor(self.ctx, &shape, element(I64));
        let st = state.get_type(self.ctx);
        Ok((
            emit!(self, ReshapeOp, values, t),
            emit!(self, ReshapeOp, next, st),
        ))
    }

    fn integer_samples(
        &mut self,
        state: Value,
        n: i64,
        width: Option<u64>,
    ) -> Result<(Value, Value)> {
        let t = tensor(self.ctx, &[n], element(I64));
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
        let min = u64::from(width.is_none());
        let results = self.while_op(vec![count, state, data], |b, v, condition| {
            let (remaining, seed, buf) = (v[0], v[1], v[2]);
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
            Ok(results)
        })?;
        Ok((results[2], results[1]))
    }
}
