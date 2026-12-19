//! Differentiate closed regions. Forward rules thread coefficients alongside
//! the primal carry. Transposition runs a second, reversed device loop.

use std::sync::Arc;

use crate::tensor::ad::*;
use crate::{
    LoopBound, LoopOptions, TensorSpec, TransformKind, cond, fori_loop,
    ir::control::{Control, Region, RegionPrimitive},
    tensor::control::{history, lane, loop_flat, scalar, write},
};

type Values = Vec<Tensor>;

// Derivative rows contain only floating leaves. Keep the mapping stable
// even when counters and masks are interspersed with differentiable state.
fn float_slots(specs: &[TensorSpec]) -> Vec<usize> {
    specs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.dtype.is_float().then_some(i))
        .collect()
}
fn float_index(values: &[Tensor], slot: usize) -> usize {
    values[..slot]
        .iter()
        .filter(|x| x.dtype().is_float())
        .count()
}

pub(crate) fn apply(c: &Arc<Control>, xs: &[Tensor], frame: TransformFrame) -> Result<Values> {
    let order = Context::jet_order();
    let primal = xs
        .iter()
        .map(|x| x.primal().cloned())
        .collect::<Result<Values>>()?;
    let tangents = xs.iter().map(|x| x.split_ad(frame).1).collect::<Vec<_>>();
    if tangents.iter().any(|d| matches!(d, Tangent::Linear(_))) {
        return Context::with_parent(|| linearize_region(c, primal, tangents, frame));
    }
    let jet = frame.kind == TransformKind::Jet;
    let k = if jet { order } else { 1 };
    let directions = (1..=k)
        .map(|degree| {
            xs.iter()
                .zip(&tangents)
                .map(|(x, t)| {
                    if jet {
                        jet::split(x, frame).1.entries().get(&degree).cloned()
                    } else if let Tangent::Value(d) = t {
                        Some(d.clone())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let out = Context::with_parent(|| forward(c, &primal, &directions, jet))?;
    let n = c.b.signature.outputs.len();
    let floats = float_slots(&c.b.signature.outputs);
    let width = floats.len();
    (0..n)
        .map(|i| {
            let y = out[i].clone();
            if !y.dtype().is_float() {
                return Ok(y);
            }
            let column = floats.binary_search(&i).expect("floating output");
            if jet {
                jet::lift(
                    y,
                    (1..=k)
                        .map(|j| (j, out[n + (j - 1) * width + column].clone()))
                        .collect(),
                    frame,
                )
            } else {
                y.lift_ad(frame, Tangent::Value(out[n + column].clone()))
            }
        })
        .collect()
}

fn forward(
    c: &Arc<Control>,
    xs: &[Tensor],
    dirs: &[Vec<Option<Tensor>>],
    jet_mode: bool,
) -> Result<Values> {
    let (carry, a, b) = c.split(xs);
    let n = carry.len();
    let k = dirs.len();
    let floats = float_slots(&c.b.signature.outputs);
    let run = |r: &Region, cap: &[Tensor], start: usize, aug: &[Tensor]| {
        let m = r.arity;
        let args = [&aug[..m], cap].concat();
        let transform = |frame| {
            let inputs = args
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    if !x.dtype().is_float() {
                        return Ok(x.clone());
                    }
                    let term = |j: usize| {
                        if i < m {
                            Some(
                                aug[m
                                    + j * floats.len()
                                    + floats.binary_search(&i).expect("floating carry")]
                                .clone(),
                            )
                        } else {
                            dirs[j][start + i - m].clone()
                        }
                    };
                    if jet_mode {
                        jet::lift(
                            x.clone(),
                            (0..k).filter_map(|j| Some((j + 1, term(j)?))).collect(),
                            frame,
                        )
                    } else {
                        x.clone()
                            .lift_ad(frame, term(0).map_or(Tangent::Zero, Tangent::Value))
                    }
                })
                .collect::<Result<Values>>()?;
            let outputs = r.program.eval(&inputs)?;
            let mut values = outputs
                .iter()
                .map(|y| y.primal().cloned())
                .collect::<Result<Values>>()?;
            for j in 1..=k {
                for &i in &floats {
                    let y = &outputs[i];
                    let d = if jet_mode {
                        jet::split(y, frame).1.entries().get(&j).cloned()
                    } else if let Tangent::Value(v) = y.split_ad(frame).1 {
                        Some(v)
                    } else {
                        None
                    };
                    let dx = match d {
                        Some(d) => d,
                        None => Context::with_parent(|| values[i].zeros_like())?,
                    };
                    values.push(dx);
                }
            }
            Ok(values)
        };
        if jet_mode {
            Context::jet(k, transform)
        } else {
            Context::scope(TransformKind::Jvp, || {
                transform(Context::current().unwrap())
            })
        }
    };
    if matches!(c.kind, RegionPrimitive::Cond) {
        return cond(
            &carry[0],
            || run(&c.a, a, n, &[]),
            || run(&c.b, b, n + a.len(), &[]),
        );
    }
    let mut state = carry.to_vec();
    for row in dirs {
        for &i in &floats {
            let (x, d) = (&carry[i], &row[i]);
            state.push(match d {
                Some(d) => d.clone(),
                None => x.zeros_like()?,
            });
        }
    }
    loop_flat(
        &state,
        c.kind,
        c.checkpoint,
        |v| Ok(c.a.eval(&v[..n], a)?.remove(0)),
        |v| run(&c.b, b, n + a.len(), v),
    )
}

struct Residuals {
    steps: Tensor,
    // Only changing carries are saved. Invariants stay as explicit inputs.
    tape: Vec<(usize, Tensor)>,
    replay: Option<Replay>,
}

// A depth-first traversal of a balanced interval tree. At reverse step i,
// the top checkpoint starts an interval ending at i. Push its midpoint
// until the top is exactly i, then pop to visit the left sibling next.
// Each level replays at most N body calls. The right half is always the
// smaller half, so the stack fits in the bit width of the trip count.
struct Replay {
    levels: usize,
    slots: Vec<usize>,
}

impl Replay {
    fn stack(&self, init: &[Tensor]) -> Result<Values> {
        let zero = scalar(0, init[0].device())?;
        let mut stack = vec![zero.clone(), zero.broadcast_left([self.levels])?];
        for &i in &self.slots {
            stack.push(init[i].broadcast_left([self.levels])?);
        }
        Ok(stack)
    }

    fn restore(
        &self,
        body: &Region,
        init: &[Tensor],
        captures: &[Tensor],
        index: &Tensor,
        stack: &[Tensor],
    ) -> Result<(Values, Values)> {
        let one = scalar(1, index.device())?;
        let unpack = |s: &[Tensor]| {
            s[2..]
                .iter()
                .map(|t| lane(t, &s[0]))
                .collect::<Result<Values>>()
        };
        let expand = |selected: &[Tensor]| {
            let mut full = init.to_vec();
            for (&i, x) in self.slots.iter().zip(selected) {
                full[i] = x.clone();
            }
            full
        };
        let mut next = loop_flat(
            stack,
            RegionPrimitive::While { max_steps: None },
            false,
            |s| lane(&s[1], &s[0])?.lt(index),
            |s| {
                let begin = lane(&s[1], &s[0])?;
                let half = index.sub(&begin)?.bitwise_right_shift_scalar(1i64)?;
                let mid = begin.add(&half)?.add(&one)?;
                let state = fori_loop(
                    &begin,
                    &mid,
                    |_, v: &Values| {
                        let all = body.eval(&expand(v), captures)?;
                        Ok(self
                            .slots
                            .iter()
                            .map(|&i| all[i].clone())
                            .collect::<Values>())
                    },
                    &unpack(s)?,
                    LoopOptions::default(),
                )?;
                let depth = s[0].add(&one)?;
                let mut out = vec![depth.clone(), write(&s[1], &depth, &mid)?];
                for (buffer, x) in s[2..].iter().zip(&state) {
                    out.push(write(buffer, &depth, x)?);
                }
                Ok(out)
            },
        )?;
        let state = expand(&unpack(&next)?);
        next[0] = next[0].sub(&one)?.clamp_min(0i64)?;
        Ok((state, next))
    }
}

fn record(c: &Arc<Control>, xs: &[Tensor]) -> Result<(Values, Option<Residuals>)> {
    let (init, a, b) = c.split(xs);
    let bound = match c.kind {
        RegionPrimitive::While { max_steps } => max_steps,
        RegionPrimitive::Scan { length } => Some(length),
        RegionPrimitive::Cond => unreachable!(),
    };
    let n = init.len();
    let device = xs[0].device();
    let remat = c.checkpoint || bound.is_none();
    let slots = if bound.is_some_and(|limit| limit <= 1) {
        vec![]
    } else {
        c.b.program.residual_slots(n, remat)
    };
    let (saved, replay) = if remat && !slots.is_empty() {
        (
            vec![],
            Some(Replay {
                // Without a static bound every nonnegative i64 trip count
                // fits in 63 levels, independently of the host pointer size.
                levels: bound.map_or(63, |limit| limit.ilog2() as usize + 1),
                slots,
            }),
        )
    } else {
        (slots, None)
    };
    // A scan's trip count is static. Without a tape there is no need
    // to augment the forward carry with a second induction variable.
    if saved.is_empty()
        && let RegionPrimitive::Scan { length } = c.kind
    {
        return Ok((
            c.bind(xs)?,
            Some(Residuals {
                steps: scalar(length as i64, device)?,
                tape: vec![],
                replay,
            }),
        ));
    }
    let one = scalar(1, device)?;
    let mut state = init.to_vec();
    state.push(scalar(0, device)?);
    for &i in &saved {
        state.push(history(
            bound.expect("only bounded loops use a tape"),
            init[i].spec(),
        )?);
    }
    let mut result = loop_flat(
        &state,
        c.kind,
        c.checkpoint,
        |v| Ok(c.a.eval(&v[..n], a)?.remove(0)),
        |v| {
            let mut next = c.b.eval(&v[..n], b)?;
            next.push(v[n].add(&one)?);
            for (&i, tape) in saved.iter().zip(&v[n + 1..]) {
                next.push(write(tape, &v[n], &v[i])?);
            }
            Ok(next)
        },
    )?;
    let tape = saved.into_iter().zip(result.drain(n + 1..)).collect();
    let steps = result.pop().unwrap();
    Ok((
        result,
        Some(Residuals {
            steps,
            tape,
            replay,
        }),
    ))
}

fn linearize_region(
    c: &Arc<Control>,
    xs: Values,
    tangents: Vec<Tangent>,
    frame: TransformFrame,
) -> Result<Values> {
    let (ys, residuals) = match c.kind {
        RegionPrimitive::Cond => (c.bind(&xs)?, None),
        _ => record(c, &xs)?,
    };
    let residuals = Arc::new(residuals);
    let xs = Arc::new(xs);
    let count = ys.len();
    let floats = float_slots(&c.b.signature.outputs);
    ys.into_iter()
        .enumerate()
        .map(|(output, y)| {
            if !y.dtype().is_float() {
                return Ok(y);
            }
            let column = floats.binary_search(&output).expect("floating output");
            let mut dy = Tangent::Zero;
            for (input, d) in tangents.iter().enumerate() {
                if matches!(d, Tangent::Zero) {
                    continue;
                }
                let values = xs.clone();
                let residuals = residuals.clone();
                let c = c.clone();
                let action = d.clone().paired(&xs[input], move |v, transpose| {
                    if !transpose {
                        let mut row = vec![None; values.len()];
                        row[input] = Some(v.clone());
                        return Ok(forward(&c, &values, &[row], false)?.remove(count + column));
                    }
                    reverse(&c, &values, residuals.as_ref().as_ref(), input, output, v)
                })?;
                dy = dy.add(action)?;
            }
            y.lift_ad(frame, dy)
        })
        .collect()
}

// Linearize only floating inputs. Index, predicate and RNG leaves are
// discrete but may still be needed as residuals by the adjoint.
fn pull(r: &Region, args: &[Tensor], ct: &[Tensor]) -> Result<Values> {
    let floats = args
        .iter()
        .filter(|x| x.dtype().is_float())
        .cloned()
        .collect::<Values>();
    let (_, back) = vjp(
        |active: &Values| {
            let mut it = active.iter();
            let all = args
                .iter()
                .map(|x| {
                    if x.dtype().is_float() {
                        it.next().unwrap().clone()
                    } else {
                        x.clone()
                    }
                })
                .collect::<Values>();
            Ok(r.program
                .eval(&all)?
                .into_iter()
                .filter(|x| x.dtype().is_float())
                .collect::<Values>())
        },
        &floats,
    )?;
    back.call(&ct.to_vec())
}

fn reverse(
    c: &Control,
    xs: &[Tensor],
    res: Option<&Residuals>,
    input: usize,
    output: usize,
    v: &Tensor,
) -> Result<Tensor> {
    let (init, a, b) = c.split(xs);
    let n = init.len();
    let floats = float_slots(&c.b.signature.outputs);
    let mut seed = floats
        .iter()
        .map(|&i| {
            if i == output {
                Ok(v.clone())
            } else {
                linear::zeros(&c.b.signature.outputs[i])
            }
        })
        .collect::<Result<Values>>()?;
    let width = seed.len();
    let zero = || xs[input].zeros_like();
    if matches!(c.kind, RegionPrimitive::Cond) {
        return cond(
            &init[0],
            || {
                if input < n + a.len() {
                    Ok(pull(&c.a, a, &seed)?.remove(float_index(a, input - n)))
                } else {
                    zero()
                }
            },
            || {
                if input >= n + a.len() {
                    Ok(pull(&c.b, b, &seed)?.remove(float_index(b, input - n - a.len())))
                } else {
                    zero()
                }
            },
        );
    }
    let res = res.ok_or_else(|| invalid("missing loop residuals"))?;
    if input >= n && input < n + a.len() {
        return zero();
    }
    let end = match c.kind {
        RegionPrimitive::Scan { length } => LoopBound::Static(length as i64),
        RegionPrimitive::While { max_steps: Some(0) } => {
            return if input < n {
                Ok(seed.remove(float_index(init, input)))
            } else {
                zero()
            };
        }
        _ => LoopBound::Dynamic(res.steps.clone()),
    };
    // Reverse and rematerialization loops are themselves differentiable.
    // Bound both by the original trip budget, even when the actual prefix
    // length is a dynamic residual from an earlier iteration.
    let options = LoopOptions {
        max_steps: match c.kind {
            RegionPrimitive::Scan { length } => Some(length),
            RegionPrimitive::While { max_steps } => max_steps,
            RegionPrimitive::Cond => unreachable!(),
        },
        ..Default::default()
    };
    let last = res.steps.sub(&scalar(1, v.device())?)?;
    let cap = input.checked_sub(n + a.len()).map(|i| float_index(b, i));
    if cap.is_some() {
        seed.push(zero()?);
    }
    let ct_len = seed.len();
    if let Some(replay) = &res.replay {
        seed.extend(replay.stack(init)?);
    }
    let mut result = fori_loop(
        0,
        end,
        |j, ct: &Values| {
            let i = last.sub(j)?;
            let (mut state, stack) = if let Some(replay) = &res.replay {
                replay.restore(&c.b, init, b, &i, &ct[ct_len..])?
            } else {
                let mut state = init.to_vec();
                for (slot, tape) in &res.tape {
                    state[*slot] = lane(tape, &i)?;
                }
                (state, vec![])
            };
            state.extend_from_slice(b);
            let mut grads = pull(&c.b, &state, &ct[..width])?;
            if let Some(k) = cap {
                let sum = ct[width].add(&grads[width + k])?;
                grads.truncate(width);
                grads.push(sum);
            } else {
                grads.truncate(width);
            }
            grads.extend(stack);
            Ok(grads)
        },
        &seed,
        options,
    )?;
    Ok(result.remove(if cap.is_some() {
        width
    } else {
        float_index(init, input)
    }))
}
