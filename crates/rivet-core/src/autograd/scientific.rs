//! Adaptive explicit integration and a matrix-free differentiable
//! least-squares layer. The ODE solves for a terminal state. Mesh decisions
//! are discrete and derivatives hold the accepted time grid fixed.
use super::{
    ImplicitOperator, SolveOptions, checkpoint, custom_linear_solve, is_grad_enabled, no_grad,
};
use crate::{DType, Error, Result, Shape, Tensor};
use std::sync::{Arc, OnceLock};

const ODE: &str = "ode_solve";
const RIDGE: &str = "implicit_ridge";

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OdeStrategy {
    /// Retain the accepted Runge–Kutta stages on the ordinary tape.
    #[default]
    Unroll,
    /// Store segment boundaries. Transpose each recomputed local discrete
    /// update in reverse time using the exact steps accepted in the primal.
    Adjoint,
}

#[derive(Clone, Copy, Debug)]
pub struct OdeOptions {
    pub strategy: OdeStrategy,
    pub initial_steps: usize,
    /// Budget of attempted macro steps, including rejected trials.
    pub max_steps: usize,
    /// Accepted macro steps between discrete adjoint checkpoints.
    pub checkpoint_interval: usize,
    pub rtol: f64,
    pub atol: f64,
}
impl Default for OdeOptions {
    fn default() -> Self {
        Self {
            strategy: OdeStrategy::Unroll,
            initial_steps: 8,
            max_steps: 4096,
            checkpoint_interval: 8,
            rtol: 1e-6,
            atol: 1e-8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OdeSolution {
    pub value: Tensor,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    /// Number of RHS evaluations in the primal, excluding derivative calls.
    pub evaluations: usize,
    pub checkpoints: usize,
}

fn norm(value: &Tensor) -> Result<f64> {
    let value = value.with_history(None);
    if value.contains_nan()? {
        return Ok(f64::NAN);
    }
    value
        .abs()?
        .max_all()?
        .to_dtype(DType::F64)?
        .to_scalar::<f64>()
}

fn same(x: &Tensor, y: &Tensor) -> bool {
    x.dtype() == y.dtype() && x.device().same_device(y.device())
}

fn check_float(x: &Tensor, op: &'static str) -> Result<()> {
    if !matches!(x.dtype(), DType::F32 | DType::F64) || x.elem_count() == 0 || !norm(x)?.is_finite()
    {
        return Err(invalid(op, "expected a nonempty finite F32 or F64 tensor"));
    }
    Ok(())
}

type Rhs = dyn Fn(f64, &Tensor, &[Tensor]) -> Result<Tensor> + Send + Sync;

fn stage(f: &Rhs, t: f64, y: &Tensor, params: &[Tensor]) -> Result<Tensor> {
    let value = f(t, y, params)?;
    if !same(y, &value) || y.shape() != value.shape() {
        return Err(invalid(
            ODE,
            "RHS must preserve state shape, dtype and device",
        ));
    }
    Ok(value)
}

fn rk4(f: &Rhs, t: f64, h: f64, y: &Tensor, params: &[Tensor]) -> Result<Tensor> {
    let half = 0.5 * h;
    let shift = |k: &Tensor, s| y.add(&k.affine(s, 0.)?);
    let a = stage(f, t, y, params)?;
    let b = stage(f, t + half, &shift(&a, half)?, params)?;
    let c = stage(f, t + half, &shift(&b, half)?, params)?;
    let d = stage(f, t + h, &shift(&c, h)?, params)?;
    let outer = a.add(&d)?.affine(h / 6., 0.)?;
    let inner = b.add(&c)?.affine(h / 3., 0.)?;
    y.add(&outer.add(&inner)?)
}

#[derive(Clone, Copy)]
struct Step {
    time: f64,
    h: f64,
}
impl Step {
    fn advance(self, f: &Rhs, y: &Tensor, params: &[Tensor]) -> Result<Tensor> {
        let half = self.h * 0.5;
        let mid = rk4(f, self.time, half, y, params)?;
        rk4(f, self.time + half, half, &mid, params)
    }
}

#[derive(Clone, Copy)]
struct Progress {
    time: f64,
    next: f64,
    attempts: usize,
}

struct Segment {
    accepted: Vec<Step>,
    end: Progress,
}

struct Integration {
    f: Arc<Rhs>,
    end: f64,
    options: OdeOptions,
}

impl Integration {
    fn trial_error(&self, previous: &Tensor, fine: &Tensor, coarse: &Tensor) -> Result<f64> {
        // The controller observes values only. Rejected stages never
        // contribute to the derivative of a subsequent accepted step.
        no_grad(|| {
            let a = previous.with_history(None).to_dtype(DType::F64)?;
            let b = fine.with_history(None).to_dtype(DType::F64)?;
            let c = coarse.with_history(None).to_dtype(DType::F64)?;
            let scale = a
                .abs()?
                .maximum(&b.abs()?)?
                .affine(self.options.rtol, self.options.atol)?;
            let ratio = b.sub(&c)?.abs()?.div(&scale)?;
            Ok(norm(&ratio)? / 15.)
        })
    }

    fn segment(
        &self,
        start: Progress,
        initial: &Tensor,
        params: &[Tensor],
    ) -> Result<(Tensor, Segment)> {
        let mut y = initial.clone();
        let mut p = start;
        let mut accepted = Vec::new();
        while p.time != self.end && accepted.len() < self.options.checkpoint_interval {
            if p.attempts >= self.options.max_steps {
                return Err(invalid(
                    ODE,
                    "integration exceeded max_steps including rejected trials",
                ));
            }
            let remaining = self.end - p.time;
            let last = p.next.abs() >= remaining.abs();
            let h = if last { remaining } else { p.next };
            if !h.is_finite() || h == 0. || p.time + h == p.time {
                return Err(invalid(ODE, "step size cannot advance time"));
            }
            let step = Step { time: p.time, h };
            p.attempts += 1;
            let coarse = no_grad(|| rk4(&*self.f, p.time, h, &y, params))?;
            let fine = step.advance(&*self.f, &y, params)?;
            let ratio = self.trial_error(&y, &fine, &coarse)?;
            if !ratio.is_finite() {
                return Err(invalid(ODE, "nonfinite RHS or error estimate"));
            }
            if ratio <= 1. {
                p.time = if last { self.end } else { p.time + h };
                accepted.push(step);
                y = fine;
            }
            p.next = h * (0.9 * ratio.powf(-0.2)).clamp(0.2, 4.);
        }
        Ok((y, Segment { accepted, end: p }))
    }
}

// Each explicit parameter is an edge of every affected segment. A reverse
// traversal adds its contributions while propagating the state cotangent.
fn pack(y: &Tensor, params: &[Tensor]) -> Result<Tensor> {
    if params.is_empty() {
        return Ok(y.clone());
    }
    let parts = std::iter::once(y)
        .chain(params)
        .map(Tensor::flatten_all)
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
}

fn unpack(x: &Tensor, shapes: &[Shape]) -> Result<(Tensor, Vec<Tensor>)> {
    if shapes.len() == 1 {
        return Ok((x.clone(), vec![]));
    }
    let mut offset = 0;
    let mut read = |s: &Shape| {
        let n = s.elem_count();
        let value = x.narrow(0, offset, n)?.reshape(s)?;
        offset += n;
        Ok(value)
    };
    let y = read(&shapes[0])?;
    Ok((y, shapes[1..].iter().map(read).collect::<Result<_>>()?))
}

/// Integrate dy/dt=rhs(t,y,params) from t0 to t1. Use a pure callback and
/// pass every differentiable coefficient in params. The accepted state is
/// two RK4 half steps. Adaptive comparisons select but do not differentiate
/// the grid. Backward integration is supported by taking t1 < t0.
pub fn ode_solve(
    rhs: impl Fn(f64, &Tensor, &[Tensor]) -> Result<Tensor> + Send + Sync + 'static,
    initial: &Tensor,
    t0: f64,
    t1: f64,
    params: &[Tensor],
    options: OdeOptions,
) -> Result<OdeSolution> {
    if !(t1 - t0).is_finite()
        || !options.rtol.is_finite()
        || !options.atol.is_finite()
        || options.rtol < 0.
        || options.atol <= 0.
        || options.initial_steps == 0
        || options.max_steps == 0
        || options.checkpoint_interval == 0
    {
        return Err(invalid(
            ODE,
            "expected finite times, nonnegative rtol and positive atol, step counts and checkpoint interval",
        ));
    }
    check_float(initial, ODE)?;
    for p in params {
        check_float(p, ODE)?;
        if !same(initial, p) {
            return Err(invalid(ODE, "parameters must match state dtype and device"));
        }
    }
    let mut p = Progress {
        time: t0,
        next: (t1 - t0) / options.initial_steps as f64,
        attempts: 0,
    };
    let mut value = initial.clone();
    let mut accepted_steps = 0;
    let mut checkpoints = 0;
    let run = Arc::new(Integration {
        f: Arc::new(rhs),
        end: t1,
        options,
    });
    let shapes: Arc<[Shape]> = std::iter::once(initial)
        .chain(params)
        .map(|x| x.shape().clone())
        .collect();
    // Separate updates from the error controller. Replaying just the
    // accepted mesh reuses its step sizes and needs eight stages per step.
    while p.time != t1 {
        let track = options.strategy == OdeStrategy::Adjoint
            && is_grad_enabled()
            && (value.requires_grad() || params.iter().any(Tensor::requires_grad));
        if track {
            let source = pack(&value, params)?;
            let snapshot: Arc<OnceLock<Segment>> = Arc::new(OnceLock::new());
            let saved = snapshot.clone();
            let run = run.clone();
            let shapes = shapes.clone();
            value = checkpoint(
                move |packed| {
                    let (mut state, params) = unpack(packed, &shapes)?;
                    if let Some(segment) = saved.get() {
                        for step in &segment.accepted {
                            state = step.advance(&*run.f, &state, &params)?
                        }
                        Ok(state)
                    } else {
                        let (y, segment) = run.segment(p, &state, &params)?;
                        saved
                            .set(segment)
                            .map_err(|_| invalid(ODE, "duplicate integration segment"))?;
                        Ok(y)
                    }
                },
                &source,
            )?;
            let segment = snapshot
                .get()
                .ok_or_else(|| invalid(ODE, "missing integration segment"))?;
            p = segment.end;
            accepted_steps += segment.accepted.len();
            checkpoints += 1;
        } else {
            let (y, segment) = run.segment(p, &value, params)?;
            p = segment.end;
            accepted_steps += segment.accepted.len();
            value = y;
        }
    }
    Ok(OdeSolution {
        value,
        accepted_steps,
        rejected_steps: p.attempts - accepted_steps,
        evaluations: p
            .attempts
            .checked_mul(12)
            .ok_or(Error::ShapeElementCountOverflow)?,
        checkpoints,
    })
}

fn dot(x: &Tensor, y: &Tensor) -> Result<f64> {
    x.to_dtype(DType::F64)?
        .mul(&y.to_dtype(DType::F64)?)?
        .sum_all()?
        .to_scalar()
}

fn cg(
    operator: &ImplicitOperator,
    b: &Tensor,
    max_steps: usize,
    options: SolveOptions,
) -> Result<Tensor> {
    let mut x = b.zeros_like()?;
    let mut residual = b.clone();
    let mut direction = residual.clone();
    let limit = options.atol + options.rtol * norm(b)?;
    if norm(&residual)? <= limit {
        return Ok(x);
    }
    let mut rr = dot(&residual, &residual)?;
    for _ in 0..max_steps {
        let applied = operator.apply(&direction)?;
        let denominator = dot(&direction, &applied)?;
        if denominator <= 0. || !denominator.is_finite() {
            return Err(invalid(
                RIDGE,
                "nonpositive or nonfinite curvature in conjugate gradients",
            ));
        }
        let alpha = rr / denominator;
        x = x.add(&direction.affine(alpha, 0.)?)?;
        residual = residual.sub(&applied.affine(alpha, 0.)?)?;
        if norm(&residual)? <= limit {
            return Ok(x);
        }
        let next = dot(&residual, &residual)?;
        direction = residual.add(&direction.affine(next / rr, 0.)?)?;
        rr = next;
    }
    Err(invalid(
        RIDGE,
        "conjugate gradients did not converge within max_steps",
    ))
}

/// Minimize ½‖Aw-b‖² + ½λ‖w‖², for a matrix A, vector b and positive scalar
/// λ. The implicit derivative solves the transposed stationary equation.
/// Both solves use matrix-free CG and check their recomputed residuals.
pub fn implicit_ridge(
    design: &Tensor,
    observations: &Tensor,
    penalty: &Tensor,
    max_steps: usize,
    options: SolveOptions,
) -> Result<Tensor> {
    for t in [design, observations, penalty] {
        check_float(t, RIDGE)?
    }
    if design.rank() != 2
        || observations.dims() != [design.dims()[0]]
        || penalty.rank() != 0
        || !same(design, observations)
        || !same(design, penalty)
        || max_steps == 0
        || penalty
            .with_history(None)
            .to_dtype(DType::F64)?
            .to_scalar::<f64>()?
            <= 0.
    {
        return Err(invalid(
            RIDGE,
            "expected A[m,n], b[m], positive scalar penalty, matching precision and positive max_steps",
        ));
    }
    let rhs = design.t()?.matmul(observations)?;
    let solve = move |operator: &ImplicitOperator, b: &Tensor| cg(operator, b, max_steps, options);
    custom_linear_solve(
        |w, p| {
            p[0].t()?
                .matmul(&p[0].matmul(w)?)?
                .add(&p[1].broadcast_mul(w)?)
        },
        &rhs,
        &[design.clone(), penalty.clone()],
        solve,
        solve,
        options,
    )
}
