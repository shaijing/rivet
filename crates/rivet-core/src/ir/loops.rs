//! Closed loop regions and their linear maps.
use super::{Expr, Primitive, Program, TensorSpec, make_ir};
use crate::{DType, Error, Result, Tensor};

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument { op: "loop", reason }
}

pub(super) fn check_index(x: &Tensor) -> Result<Tensor> {
    let value = x.detach();
    if x.dtype().is_int() {
        return Ok(value);
    }
    let limit = match x.dtype() {
        DType::F16 => 1u64 << 11,
        DType::BF16 => 1u64 << 8,
        DType::F32 => 1u64 << 24,
        _ => 1u64 << 53,
    } as f64;
    if value
        .to_dtype(DType::F64)?
        .to_vec::<f64>()?
        .iter()
        .any(|x| !x.is_finite() || x.fract() != 0. || x.abs() >= limit)
    {
        return Err(invalid(
            "expected a finite exactly representable integer loop bound",
        ));
    }
    Ok(value)
}

pub(super) fn guard(pred: &Tensor, value: &Tensor) -> Result<Tensor> {
    if pred
        .detach()
        .to_dtype(DType::F64)?
        .to_vec::<f64>()?
        .iter()
        .any(|&x| x != 0.)
    {
        return Err(invalid("loop exceeded max_steps"));
    }
    Ok(value.clone())
}

fn signature(program: &Program, inputs: &[TensorSpec], output: &TensorSpec) -> Result<()> {
    if program.inputs() != inputs || program.output_specs() != std::slice::from_ref(output) {
        return Err(invalid("loop region signature mismatch"));
    }
    Ok(())
}

impl Expr {
    /// Produces numeric zero/one masks. The comparison is discrete.
    pub fn lt(&self, rhs: &Self) -> Result<Self> {
        self.bind(Primitive::Less, &[self, rhs])
    }
    pub fn lt_scalar(&self, x: f64) -> Result<Self> {
        self.lt(&self.scalar(x)?)
    }

    /// None selects a runtime-sized tape with no user-specified limit.
    pub fn while_loop(
        &self,
        condition: &Program,
        body: &Program,
        max_steps: impl Into<Option<usize>>,
    ) -> Result<Self> {
        let args = std::slice::from_ref(self.spec());
        let predicate = TensorSpec::new((), self.spec.dtype, self.spec.device.clone())?;
        signature(condition, args, &predicate)?;
        signature(body, args, self.spec())?;
        self.bind(
            Primitive::Loop(Loop::new(
                LoopInfo {
                    limit: max_steps.into().unwrap_or(usize::MAX),
                    ..Default::default()
                },
                vec![condition.clone(), body.clone()],
            )),
            &[self],
        )
    }

    pub fn dynamic_fori_loop(
        &self,
        lower: &Self,
        upper: &Self,
        body: &Program,
        max_steps: usize,
    ) -> Result<Self> {
        let index = TensorSpec::new((), lower.spec.dtype, self.spec.device.clone())?;
        if lower.spec() != &index
            || upper.spec() != &index
            || (!index.dtype.is_int() && index.dtype != self.spec.dtype)
        {
            return Err(invalid(
                "expected matching integer bounds or scalar bounds with the carry dtype",
            ));
        }
        let signature_inputs = [index, self.spec().clone()];
        signature(body, &signature_inputs, self.spec())?;
        self.bind(
            Primitive::Loop(Loop::new(
                LoopInfo {
                    limit: max_steps,
                    ..Default::default()
                },
                vec![body.clone()],
            )),
            &[self, lower, upper],
        )
    }
}

use super::CompiledProgram;
use crate::autograd::scan::{ScanValue, stack};
use rivet_ir::{LoopInfo, RegionKind};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Loop {
    pub(super) info: LoopInfo,
    pub(super) regions: Arc<[Program]>,
    kernels: Arc<[CompiledProgram]>,
    maps: Arc<[std::sync::OnceLock<(Program, Program)>; 2]>,
}

impl Loop {
    pub(super) fn new(info: LoopInfo, regions: Vec<Program>) -> Self {
        Self {
            info,
            regions: regions.into(),
            kernels: Default::default(),
            maps: Default::default(),
        }
    }
    pub(super) fn linear_block(&self, i: usize) -> Self {
        Self {
            info: LoopInfo {
                input: Some(i),
                ..self.info
            },
            regions: self.regions.clone(),
            kernels: Default::default(),
            maps: Default::default(),
        }
    }
    pub(super) fn fixed(&self) -> bool {
        self.scan() || self.info.counted
    }
    pub(super) fn body(&self) -> &Program {
        self.regions.last().expect("verified loop body")
    }
    pub(super) fn scan(&self) -> bool {
        self.body().outputs().len() == 2
    }
    pub(super) fn kind(&self) -> RegionKind {
        if self.scan() {
            RegionKind::Scan(self.info)
        } else if self.regions.len() == 2 {
            RegionKind::While(self.info)
        } else {
            RegionKind::For(self.info)
        }
    }
    pub(super) fn name(&self) -> &'static str {
        if self.scan() {
            "scan"
        } else if self.regions.len() == 2 {
            "while"
        } else {
            "for"
        }
    }
    pub(super) fn arity(&self) -> usize {
        (if self.fixed() {
            self.body().inputs().len()
        } else if self.regions.len() == 2 {
            1
        } else {
            3
        }) + usize::from(self.info.input.is_some())
    }
    pub(super) fn infer(&self, args: &[&TensorSpec]) -> Result<TensorSpec> {
        let m = self.info;
        let batch = args[0]
            .shape
            .dims()
            .get(..m.batch_rank)
            .ok_or_else(|| invalid("invalid batch rank"))?;
        let leading = |s: &TensorSpec, prefix: &[usize]| {
            TensorSpec::new([prefix, s.shape.dims()].concat(), s.dtype, s.device.clone())
        };
        let body = self.body();
        let mut inputs = body.inputs().to_vec();
        let mut out = body.output_specs()[0].clone();
        if self.scan() {
            inputs[1] = leading(&inputs[1], &[m.limit])?;
            if m.history {
                out = leading(&body.output_specs()[1], &[m.limit])?;
            }
        } else if !m.counted && self.regions.len() == 1 {
            inputs = vec![out.clone(), inputs[0].clone(), inputs[0].clone()]
        }
        if let Some(i) = m.input {
            let mut seed = inputs[i].clone();
            if m.transpose {
                std::mem::swap(&mut seed, &mut out)
            }
            inputs.push(seed);
        }
        for (s, a) in inputs.iter().zip(args) {
            if leading(s, batch)? != **a {
                return Err(invalid("loop operand signature mismatch"));
            }
        }
        leading(&out, batch)
    }

    pub(super) fn compile_regions(
        &mut self,
        record: &mut impl FnMut(&CompiledProgram),
    ) -> Result<()> {
        let mut kernels = vec![];
        if let Some((p, map)) = self.derivative()? {
            kernels.push(p.compile()?);
            kernels.push(map.compile()?);
        } else {
            kernels.push(self.body().compile()?);
        }
        if self.regions.len() == 2 {
            kernels.push(self.regions[0].compile()?)
        }
        kernels.iter().for_each(record);
        self.kernels = kernels.into();
        Ok(())
    }
    fn eval<T: StepValue>(&self, index: usize, p: &Program, args: &[T]) -> Result<Vec<T>> {
        T::eval(p, self.kernels.get(index), args)
    }
    pub(super) fn execute(&self, args: &[&Tensor]) -> Result<Tensor> {
        let xs = args.iter().map(|x| (*x).clone()).collect::<Vec<_>>();
        self.run(&xs, None)
    }
    fn run(&self, xs: &[Tensor], history: Option<&mut Option<Tensor>>) -> Result<Tensor> {
        if self.info.batch_rank > 0 {
            let specs = xs.iter().map(TensorSpec::of).collect::<Vec<_>>();
            let out = self.infer(&specs.iter().collect::<Vec<_>>())?;
            let mut lane = self.clone();
            lane.info.batch_rank -= 1;
            lane.info.streams &= !(1 << lane.info.batch_rank);
            let n = out.shape.dims()[0];
            let mut histories = vec![];
            if n == 0 {
                if let Some(slot) = history {
                    let mut y = self.clone();
                    y.info.history = true;
                    let spec = y.infer(&specs.iter().collect::<Vec<_>>())?;
                    *slot = Some(Tensor::zeros(spec.shape, spec.dtype, &spec.device)?);
                }
                return Tensor::zeros(out.shape, out.dtype, &out.device);
            }
            let mut values = vec![];
            for i in 0..n {
                let _lane = (self.info.streams & (1 << lane.info.batch_rank) != 0)
                    .then(|| super::random::loop_lane(i));
                let row = xs.iter().map(|x| x.get(i)).collect::<Result<Vec<_>>>()?;
                let mut ys = None;
                values.push(lane.run(&row, history.is_some().then_some(&mut ys))?);
                if let Some(y) = ys {
                    histories.push(y)
                }
            }
            if let Some(slot) = history {
                let shape = histories[0].shape().clone();
                *slot = Some(stack(histories, &shape, 0)?)
            }
            return stack(values, &out.shape.dims()[1..].into(), 0);
        }
        if self.fixed() {
            return self.scan_result(xs, history);
        }
        let m = self.info;
        let counted = self.regions.len() == 1;
        let bounds = if counted {
            let read = |t: &Tensor| check_index(t)?.to_dtype(DType::I64)?.to_scalar::<i64>();
            Some((read(&xs[1])?, read(&xs[2])?))
        } else {
            None
        };
        if let Some((lo, hi)) = bounds
            && hi > lo
            && hi.abs_diff(lo) > m.limit as u64
        {
            return Err(invalid("loop exceeded max_steps"));
        }
        let mut carry = xs[0].clone();
        let mut d = xs.last().expect("loop operands").clone();
        // Only transpose needs a tape. Each frame contains the residual
        // suffix of the step primal, never the entire loop state.
        let mut tape = vec![];
        let derivative = self.derivative()?;
        for step in 0..=m.limit {
            let inputs = if let Some((lo, hi)) = bounds {
                if hi <= lo || step as u64 >= hi.abs_diff(lo) {
                    break;
                }
                vec![
                    Tensor::full(lo.wrapping_add_unsigned(step as u64), (), carry.device())?
                        .to_dtype(xs[1].dtype())?,
                    carry.clone(),
                ]
            } else {
                let values = vec![carry.clone()];
                let pred = crate::autograd::no_grad(|| {
                    self.eval(
                        1 + usize::from(m.input.is_some()),
                        &self.regions[0],
                        &[carry.detach()],
                    )
                })?
                .remove(0);
                if pred.detach().to_dtype(DType::F64)?.to_scalar::<f64>()? == 0. {
                    break;
                }
                values
            };
            if step == m.limit {
                return Err(invalid("loop exceeded max_steps"));
            }
            if let Some((primal, map)) = &derivative {
                let mut r = self.eval(0, primal, &inputs)?;
                carry = r.remove(0);
                if m.transpose {
                    tape.push(r)
                } else {
                    r.push(d);
                    d = self.eval(1, map, &r)?.remove(0);
                }
            } else {
                carry = self.eval(0, self.body(), &inputs)?.remove(0)
            }
        }
        if let Some((_, map)) = derivative {
            for mut r in tape.into_iter().rev() {
                r.push(d);
                d = self.eval(1, &map, &r)?.remove(0);
            }
        }
        Ok(if m.input.is_some() { d } else { carry })
    }

    fn derivative(&self) -> Result<Option<(Program, Program)>> {
        if self.info.input.is_none() {
            return Ok(None);
        }
        let cache = &self.maps[usize::from(self.info.transpose)];
        if let Some(pair) = cache.get() {
            return Ok(Some(pair.clone()));
        }
        let mut body = self.body().clone();
        // Each linear call carries one independent direction. Omit inactive
        // inputs and unused yields rather than evaluating their singular rules.
        if self.scan() && !self.info.history {
            body = body.pruned_outputs(&body.outputs()[..1]);
        }
        let active = if self.fixed() {
            let mut active = vec![0];
            if let Some(j) = self.info.input
                && j != 0
            {
                active.push(j)
            }
            active
        } else {
            vec![body.inputs().len() - 1]
        };
        let pair = body.linearize_selected(&active, true, self.info.transpose)?;
        let map = if self.info.transpose {
            super::transpose(pair.linear())?
        } else {
            pair.linear().clone()
        };
        Ok(Some(
            cache
                .get_or_init(|| (pair.primal().clone(), map.lowered().clone()))
                .clone(),
        ))
    }

    pub(super) fn expanded(&self, inputs: &[TensorSpec]) -> Result<Program> {
        if !self.fixed() || self.info.batch_rank != 0 {
            return Err(invalid(
                "higher derivatives require an unmapped static loop",
            ));
        }
        make_ir(|xs| Ok(vec![self.run_scan(xs)?]), inputs)
    }
    // Reuse the recurrence with symbolic values when differentiating a linear block.
    fn run_scan<T: StepValue>(&self, args: &[T]) -> Result<T> {
        self.scan_result(args, None)
    }
    pub(super) fn paired(&self, args: &[Tensor], history: &mut Option<Tensor>) -> Result<Tensor> {
        self.run(args, Some(history))
    }
    fn scan_result<T: StepValue>(&self, args: &[T], history: Option<&mut Option<T>>) -> Result<T> {
        let m = self.info;
        let body = self.body();
        let lane = &body.inputs()[1].shape;
        let outputs = body.output_specs();
        let y = &outputs.last().expect("verified body output").shape;
        let mut c = args[0].clone();
        let seed = args.last().expect("loop operands");
        let mut d = if m.input.is_none() {
            c.clone()
        } else if m.input == Some(0) && !m.transpose || m.transpose && !m.history {
            seed.clone()
        } else {
            c.zero()?
        };
        // A symbolic sequence can specialize to length zero after the
        // body was traced. The carry map is the identity and no frame runs.
        if m.limit == 0 && self.scan() {
            if let Some(slot) = history {
                *slot = Some(c.empty(&outputs[1])?);
                return Ok(c);
            }
            if m.transpose
                && let Some(j) = m.input
                && j != 0
            {
                return args[j].zero();
            }
            if m.history && !m.transpose {
                return c.empty(&outputs[1]);
            }
            return Ok(d);
        }
        let mut ys = vec![];
        let mut tape = vec![];
        let derivative = self.derivative()?;
        for step in 0..m.limit {
            let i = if m.reverse { m.limit - 1 - step } else { step };
            let mut inputs = args[..body.inputs().len()].to_vec();
            inputs[0] = c;
            inputs[1] = if m.counted {
                args[1].offset(i)?
            } else {
                args[1].element(i, lane)?
            };
            let p = derivative.as_ref().map_or(body, |(p, _)| p);
            let mut result = self.eval(0, p, &inputs)?;
            c = result.remove(0);
            let mut value = if m.counted || (derivative.is_some() && !m.history) {
                None
            } else {
                Some(result.remove(0))
            };
            if let Some((_, map)) = &derivative {
                if m.transpose {
                    tape.push((i, result));
                    continue;
                }
                result.push(d);
                match m.input {
                    Some(1) => result.push(seed.element(i, lane)?),
                    Some(0) | None => {}
                    _ => result.push(seed.clone()),
                }
                let mut dy = self.eval(1, map, &result)?;
                d = dy.remove(0);
                value = dy.pop();
            }
            if m.history || history.is_some() {
                ys.push(value.expect("verified history output"))
            }
        }
        if m.transpose {
            let j = m.input.expect("transposed input block");
            let map = &derivative.as_ref().expect("transposed loop map").1;
            let mut sum = None;
            for (i, mut r) in tape.into_iter().rev() {
                r.push(d);
                if m.history {
                    r.push(seed.element(i, y)?)
                }
                let mut adj = self.eval(1, map, &r)?;
                if j == 1 {
                    ys.push(adj.remove(1))
                } else if j > 1 {
                    let v = adj.remove(1);
                    sum = Some(match sum {
                        None => v,
                        Some(old) => v.plus(&old)?,
                    });
                }
                d = adj.remove(0);
            }
            if j == 0 {
                return Ok(d);
            }
            if j > 1 {
                return sum.ok_or_else(|| invalid("empty scan"));
            }
            if !m.reverse {
                ys.reverse()
            }
            return stack(ys, lane, 0);
        }
        if m.reverse {
            ys.reverse()
        }
        if let Some(history) = history {
            *history = Some(stack(ys, y, 0)?);
            return Ok(c);
        }
        if !m.history {
            return Ok(if derivative.is_some() { d } else { c });
        }
        stack(ys, y, 0)
    }
}

trait StepValue: ScanValue {
    fn offset(&self, i: usize) -> Result<Self>;
    fn eval(p: &Program, kernel: Option<&CompiledProgram>, args: &[Self]) -> Result<Vec<Self>>;
    fn zero(&self) -> Result<Self>;
    fn plus(&self, b: &Self) -> Result<Self>;
}
impl StepValue for Tensor {
    fn offset(&self, i: usize) -> Result<Self> {
        self.add(&Tensor::full(i as i64, (), self.device())?)
    }
    fn eval(p: &Program, kernel: Option<&CompiledProgram>, args: &[Self]) -> Result<Vec<Self>> {
        kernel.map_or_else(|| p.run(args), |k| k.run(args))
    }
    fn zero(&self) -> Result<Self> {
        self.zeros_like()
    }
    fn plus(&self, b: &Self) -> Result<Self> {
        self.add(b)
    }
}
impl StepValue for Expr {
    fn offset(&self, i: usize) -> Result<Self> {
        self.add(&self.integer(i as i64, DType::I64)?)
    }
    fn eval(p: &Program, kernel: Option<&CompiledProgram>, args: &[Self]) -> Result<Vec<Self>> {
        debug_assert!(kernel.is_none());
        p.replay(args)
    }
    fn zero(&self) -> Result<Self> {
        self.zeros_like()
    }
    fn plus(&self, b: &Self) -> Result<Self> {
        self.add(b)
    }
}

// Trace a closed step with temporary parameters for the enclosing scope.
// Only live captures become loop operands.
thread_local! {
 static CAPTURES:std::cell::RefCell<Vec<(super::ArenaId,Vec<Expr>)>>=const{std::cell::RefCell::new(Vec::new())};
}
pub(super) fn lifted(x: &Expr) -> Option<Expr> {
    CAPTURES.with_borrow(|stack| {
        let mut v = x;
        for (arena, args) in stack {
            if v.id.0 == *arena {
                v = args.get(v.id())?;
            }
        }
        (!std::ptr::eq(x, v)).then(|| v.clone())
    })
}
impl Expr {
    pub(crate) fn trace_scan(
        &self,
        xs: &Expr,
        lane: &crate::Shape,
        n: usize,
        reverse: bool,
        expected: Option<&TensorSpec>,
        f: &mut impl FnMut(&Expr, &Expr) -> Result<(Expr, Expr)>,
    ) -> Result<(Expr, Expr)> {
        let (body, args) = self.trace_step(xs, lane, |c, x| {
            let (next, y) = f(c, x)?;
            Ok(vec![next, y])
        })?;
        if expected.is_some_and(|s| *s != body.output_specs()[1]) {
            return Err(invalid(
                "output shape, dtype and device must match the step signature",
            ));
        }
        let refs = args.iter().collect::<Vec<_>>();
        let mut op = Loop::new(
            LoopInfo {
                limit: n,
                reverse,
                ..Default::default()
            },
            vec![body],
        );
        let carry = Primitive::Loop(op.clone());
        op.info.history = true;
        let mut values = self
            .bind_many(&[carry, Primitive::Loop(op)], &refs)?
            .into_iter();
        Ok((
            values.next().expect("carry"),
            values.next().expect("history"),
        ))
    }
    /// Trace a static range once. The index is a discrete scalar expression.
    pub fn fori_loop(
        &self,
        lower: isize,
        upper: isize,
        f: impl FnOnce(&Expr, &Expr) -> Result<Expr>,
    ) -> Result<Expr> {
        if lower >= upper {
            return Ok(self.clone());
        }
        let start = self.integer(lower as i64, DType::I64)?;
        let (body, args) = self.trace_step(&start, &start.spec.shape, |c, i| Ok(vec![f(i, c)?]))?;
        let op = Loop::new(
            LoopInfo {
                limit: upper.abs_diff(lower),
                counted: true,
                ..Default::default()
            },
            vec![body],
        );
        self.bind(Primitive::Loop(op), &args.iter().collect::<Vec<_>>())
    }
    fn trace_step(
        &self,
        xs: &Expr,
        lane: &crate::Shape,
        f: impl FnOnce(&Expr, &Expr) -> Result<Vec<Expr>>,
    ) -> Result<(Program, Vec<Expr>)> {
        let mut inputs = vec![
            self.spec.clone(),
            TensorSpec::new(lane, xs.spec.dtype, xs.spec.device.clone())?,
        ];
        let owner = self
            .trace
            .upgrade()
            .ok_or_else(|| invalid("expired trace"))?;
        inputs.extend_from_slice(
            owner
                .lock()
                .map_err(|_| invalid("trace lock poisoned"))?
                .as_ref()
                .ok_or_else(|| invalid("expired trace"))?
                .specs(),
        );
        let p = make_ir(
            |a| {
                CAPTURES.with_borrow_mut(|s| s.push((self.id.0, a[2..].to_vec())));
                let _guard = std::mem::DropGuard::new((), |_| {
                    CAPTURES.with_borrow_mut(|s| {
                        s.pop();
                    })
                });
                Ok(f(&a[0], &a[1])?
                    .into_iter()
                    .map(|v| lifted(&v).unwrap_or(v))
                    .collect())
            },
            &inputs,
        )?;
        let outputs = p.output_specs();
        if outputs[0] != self.spec {
            return Err(invalid("carry shape, dtype and device must match init"));
        }

        let live = p.live_values(p.outputs(), true, |_| false);
        let ids = (0..inputs.len())
            .filter(|&i| i < 2 || live[i])
            .collect::<Vec<_>>();
        let body = p.subprogram(ids.iter().copied(), &live, p.outputs())?;
        let mut args = vec![self.clone(), xs.clone()];
        for &i in &ids[2..] {
            args.push(Expr {
                id: super::ValueId(self.id.0, i - 2),
                spec: inputs[i].clone(),
                ..self.clone()
            });
        }
        Ok((body, args))
    }
}
