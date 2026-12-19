//! Differentiate closed regions. Forward rules thread coefficients alongside
//! the primal carry. Transposition runs a second, reversed device loop.
use super::*;
use crate::{
    LoopBound, LoopOptions, TransformKind, cond, fori_loop,
    ir::control::{Control, Region, RegionPrimitive},
    tensor::control::{history, lane, loop_flat, scalar, write},
};
use std::sync::Arc;

type Values = Vec<Tensor>;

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
    let n = out.len() / (k + 1);
    (0..n)
        .map(|i| {
            let y = out[i].clone();
            if !y.dtype().is_float() {
                return Ok(y);
            }
            if jet {
                jet::lift(
                    y,
                    (1..=k).map(|j| (j, out[j * n + i].clone())).collect(),
                    frame,
                )
            } else {
                y.lift_ad(frame, Tangent::Value(out[n + i].clone()))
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
                            Some(aug[(j + 1) * m + i].clone())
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
                for (i, y) in outputs.iter().enumerate() {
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
        for (x, d) in carry.iter().zip(row) {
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
}
fn record(c: &Control, xs: &[Tensor]) -> Result<(Values, Option<Residuals>)> {
    let (init, a, b) = c.split(xs);
    let limit = match c.kind {
        RegionPrimitive::While {
            max_steps: Some(limit),
        }
        | RegionPrimitive::Scan { length: limit } => limit,
        _ => {
            return Err(invalid(
                "reverse mode requires a static loop length or max_steps",
            ));
        }
    };
    let n = init.len();
    let device = xs[0].device();
    let one = scalar(1, device)?;
    let mut state = init.to_vec();
    state.push(scalar(0, device)?);
    let mut saved = vec![];
    if !c.checkpoint && limit != 0 {
        for (i, x) in init.iter().enumerate() {
            if c.b.program.needs_residual(i) {
                saved.push(i);
                state.push(history(limit, x.spec())?);
            }
        }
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
    Ok((result, Some(Residuals { steps, tape })))
}

fn linearize_region(
    c: &Arc<Control>,
    xs: Values,
    tangents: Vec<Tangent>,
    frame: TransformFrame,
) -> Result<Values> {
    let (ys, residuals) = match c.kind {
        RegionPrimitive::Cond | RegionPrimitive::While { max_steps: None } => (c.bind(&xs)?, None),
        _ => record(c, &xs)?,
    };
    let residuals = Arc::new(residuals);
    let xs = Arc::new(xs);
    let count = ys.len();
    ys.into_iter()
        .enumerate()
        .map(|(output, y)| {
            if !y.dtype().is_float() {
                return Ok(y);
            }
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
                        return Ok(forward(&c, &values, &[row], false)?.remove(count + output));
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
    let grads = back.call(
        &ct.iter()
            .filter(|x| x.dtype().is_float())
            .cloned()
            .collect(),
    )?;
    let mut it = grads.into_iter();
    args.iter()
        .map(|x| {
            if x.dtype().is_float() {
                Ok(it.next().unwrap())
            } else {
                x.zeros_like()
            }
        })
        .collect()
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
    let mut seed =
        c.b.signature
            .outputs
            .iter()
            .map(linear::zeros)
            .collect::<Result<Values>>()?;
    seed[output] = v.clone();
    let zero = || xs[input].zeros_like();
    if matches!(c.kind, RegionPrimitive::Cond) {
        return cond(
            &init[0],
            || {
                if input < n + a.len() {
                    Ok(pull(&c.a, a, &seed)?.remove(input - n))
                } else {
                    zero()
                }
            },
            || {
                if input >= n + a.len() {
                    Ok(pull(&c.b, b, &seed)?.remove(input - n - a.len()))
                } else {
                    zero()
                }
            },
        );
    }
    let res =
        res.ok_or_else(|| invalid("reverse mode through a dynamic loop requires max_steps"))?;
    if input >= n && input < n + a.len() {
        return zero();
    }
    let end = match c.kind {
        RegionPrimitive::Scan { length } => LoopBound::Static(length as i64),
        RegionPrimitive::While { max_steps: Some(0) } => {
            return if input < n {
                Ok(seed.remove(input))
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
    let cap = input.checked_sub(n + a.len());
    if cap.is_some() {
        seed.push(zero()?);
    }
    let mut result = fori_loop(
        0,
        end,
        |j, ct: &Values| {
            let i = last.sub(j)?;
            let mut state = init.to_vec();
            if c.checkpoint {
                state = fori_loop(0, &i, |_, s: &Values| c.b.eval(s, b), &state, options)?;
            } else {
                for (slot, tape) in &res.tape {
                    state[*slot] = lane(tape, &i)?;
                }
            }
            state.extend_from_slice(b);
            let mut grads = pull(&c.b, &state, &ct[..n])?;
            if let Some(k) = cap {
                let sum = ct[n].add(&grads[n + k])?;
                grads.truncate(n);
                grads.push(sum);
            } else {
                grads.truncate(n);
            }
            Ok(grads)
        },
        &seed,
        options,
    )?;
    Ok(result.remove(if cap.is_some() { n } else { input }))
}
