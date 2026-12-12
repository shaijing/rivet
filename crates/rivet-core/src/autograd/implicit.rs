//! Matrix-free implicit differentiation. Only the equation at the accepted
//! solution is recorded; the numerical algorithms never enter the tape.
use super::{LinearMap, TensorSpec, custom::CustomRule, linearize, mode, no_grad};
use crate::{DType, Error, Result, Tensor};
use std::sync::Arc;

/// Accept an infinity-norm residual at most atol + rtol * reference.
/// The reference is the RHS norm, or the initial residual norm for a root.
#[derive(Clone, Copy, Debug)]
pub struct SolveOptions {
    pub rtol: f64,
    pub atol: f64,
}
impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            rtol: 1e-5,
            atol: 1e-7,
        }
    }
}

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

fn norm(x: &Tensor) -> Result<f64> {
    if x.elem_count() == 0 {
        return Ok(0.);
    }
    if x.contains_nan()? {
        return Ok(f64::NAN);
    }
    let n = x.abs()?.max_all()?;
    match n.dtype() {
        DType::F32 => Ok(n.to_scalar::<f32>()? as f64),
        _ => n.to_scalar(),
    }
}

impl SolveOptions {
    fn validate(self, op: &'static str, x: &Tensor) -> Result<()> {
        if !matches!(x.dtype(), DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op,
                dtype: x.dtype(),
            });
        }
        if ![self.atol, self.rtol]
            .iter()
            .all(|n| n.is_finite() && *n >= 0.)
        {
            return Err(invalid(op, "expected finite nonnegative tolerances"));
        }
        Ok(())
    }

    fn check(self, op: &'static str, residual: &Tensor, reference: f64) -> Result<()> {
        let error = norm(residual)?;
        let limit = self.atol + self.rtol * reference;
        if !reference.is_finite() || !error.is_finite() || !limit.is_finite() || error > limit {
            return Err(invalid(
                op,
                "solver did not converge to a finite solution within tolerance",
            ));
        }
        Ok(())
    }
}

type Action = dyn Fn(&Tensor) -> Result<Tensor> + Send + Sync;
type Solver = dyn Fn(&ImplicitOperator, &Tensor) -> Result<Tensor> + Send + Sync;

/// A square operator supplied to a numerical solver. It can evaluate the
/// root equation, a Jacobian action, or a transposed Jacobian action.
#[derive(Clone)]
pub struct ImplicitOperator {
    spec: TensorSpec,
    action: Arc<Action>,
}

impl ImplicitOperator {
    fn linear(map: LinearMap) -> Self {
        Self {
            spec: map.program().inputs()[0].clone(),
            action: Arc::new(move |x| Ok(map.apply(std::slice::from_ref(x))?.remove(0))),
        }
    }

    fn check(&self, x: &Tensor) -> Result<()> {
        if TensorSpec::of(x) != self.spec {
            return Err(invalid(
                "implicit_operator",
                "operator and solution must preserve shape, dtype and device",
            ));
        }
        Ok(())
    }

    /// Evaluate without recording numerical iterations.
    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        self.check(x)?;
        no_grad(|| {
            let y = (self.action)(&x.with_history(None))?;
            self.check(&y)?;
            Ok(y.with_history(None))
        })
    }

    fn solve(
        &self,
        op: &'static str,
        solver: &Solver,
        rhs: &Tensor,
        options: SolveOptions,
    ) -> Result<Tensor> {
        no_grad(|| {
            let rhs = rhs.with_history(None);
            let x = solver(self, &rhs)?.with_history(None);
            self.check(&x)?;
            if !norm(&x)?.is_finite() {
                return Err(invalid(op, "solver returned a nonfinite solution"));
            }
            options.check(op, &self.apply(&x)?.sub(&rhs)?, norm(&rhs)?)?;
            Ok(x)
        })
    }
}

pub(super) struct ImplicitRule {
    pub(super) op: &'static str,
    pub(super) jacobian: LinearMap,
    solve: Arc<Solver>,
    transpose: Arc<Solver>,
    options: SolveOptions,
}

impl ImplicitRule {
    pub(super) fn apply(&self, rhs: &Tensor, transpose: bool) -> Result<Tensor> {
        if !mode::active().id.is_eager() {
            return Err(super::higher_order(self.op, rhs.dtype()));
        }
        let (op, map, solver) = if transpose {
            (
                "transpose_solve",
                self.jacobian.transpose()?,
                &self.transpose,
            )
        } else {
            ("tangent_solve", self.jacobian.clone(), &self.solve)
        };
        ImplicitOperator::linear(map).solve(op, solver.as_ref(), rhs, self.options)
    }

    fn attach(self, x: Tensor, residual: &Tensor) -> Result<Tensor> {
        // The sole incoming edge is b-A(p)x or -F(x,p), with x constant.
        // Thus the usual engine computes all parameter partials and merges
        // repeated parameter positions without ever tracing the solver.
        x.record([residual], || Ok(CustomRule::implicit(self)))
    }
}

fn jacobian_at(
    equation: impl FnOnce(&Tensor) -> Result<Tensor>,
    x: &Tensor,
    linear: bool,
) -> Result<LinearMap> {
    // The operator is reused in later sweeps after the primal trace closes.
    let _scope = mode::enter(mode::Layer::default());
    let (value, trace) = linearize(
        |v| {
            let value = equation(v)?;
            if mode::active().has_opaque_use() {
                return Err(invalid(
                    "implicit_operator",
                    "opaque or detached operator input",
                ));
            }
            Ok(value)
        },
        x,
    )?;
    if TensorSpec::of(&value) != TensorSpec::of(x) {
        return Err(invalid(
            "implicit_operator",
            "equation output must match the unknown",
        ));
    }
    if linear {
        if norm(&value)? != 0. {
            return Err(invalid(
                "custom_linear_solve",
                "matvec must map zero to zero",
            ));
        }
        trace.check_custom_linear()?;
    }
    trace.verified()
}

/// Solve A(params)x=b. The derivative calls solve(A, db-dA x); its adjoint
/// calls transpose_solve(Aᵀ, seed). Supply all differentiable operands in
/// params. Both solvers must return a solution in the RHS tensor space.
pub fn custom_linear_solve(
    matvec: impl Fn(&Tensor, &[Tensor]) -> Result<Tensor>,
    b: &Tensor,
    params: &[Tensor],
    solve: impl Fn(&ImplicitOperator, &Tensor) -> Result<Tensor> + Send + Sync + 'static,
    transpose_solve: impl Fn(&ImplicitOperator, &Tensor) -> Result<Tensor> + Send + Sync + 'static,
    options: SolveOptions,
) -> Result<Tensor> {
    const OP: &str = "custom_linear_solve";
    options.validate(OP, b)?;
    let constants = params
        .iter()
        .map(|t| t.with_history(None))
        .collect::<Vec<_>>();
    let jacobian = jacobian_at(|t| matvec(t, &constants), &b.zeros_like()?, true)?;
    let op = ImplicitOperator::linear(jacobian.clone());
    let x = op.solve(OP, &solve, b, options)?;
    let ax = matvec(&x, params)?;
    op.check(&ax)?;
    let residual = b.sub(&ax)?;
    // Recheck the original user equation as well as the lowered operator.
    options.check(
        OP,
        &residual.with_history(None),
        norm(&b.with_history(None))?,
    )?;
    ImplicitRule {
        op: OP,
        jacobian,
        solve: Arc::new(solve),
        transpose: Arc::new(transpose_solve),
        options,
    }
    .attach(x, &residual)
}

/// Solve F(x,params)=0. The initial guess is numerical state only. The
/// tangent solver receives (D_x F, -D_p F dp), while the transpose solver
/// receives ((D_x F)ᵀ, seed). Assumes a locally unique differentiable root
/// with nonsingular D_x F. The implicit derivative supports first order.
pub fn custom_root(
    f: impl Fn(&Tensor, &[Tensor]) -> Result<Tensor> + Send + Sync + 'static,
    initial_guess: &Tensor,
    params: &[Tensor],
    solve: impl FnOnce(&ImplicitOperator, &Tensor) -> Result<Tensor>,
    tangent_solve: impl Fn(&ImplicitOperator, &Tensor) -> Result<Tensor> + Send + Sync + 'static,
    transpose_solve: impl Fn(&ImplicitOperator, &Tensor) -> Result<Tensor> + Send + Sync + 'static,
    options: SolveOptions,
) -> Result<Tensor> {
    const OP: &str = "custom_root";
    options.validate(OP, initial_guess)?;
    let initial = initial_guess.with_history(None);
    let constants = params
        .iter()
        .map(|t| t.with_history(None))
        .collect::<Vec<_>>();
    let f = Arc::new(f);
    let evaluate = f.clone();
    let op = ImplicitOperator {
        spec: TensorSpec::of(&initial),
        action: Arc::new(move |t| evaluate(t, &constants)),
    };
    let reference = norm(&op.apply(&initial)?)?;
    let x = no_grad(|| solve(&op, &initial))?.with_history(None);
    op.check(&x)?;
    if !norm(&x)?.is_finite() {
        return Err(invalid(OP, "solver returned a nonfinite solution"));
    }
    let residual = f(&x, params)?.neg()?;
    op.check(&residual)?;
    options.check(OP, &residual.with_history(None), reference)?;
    if !super::is_grad_enabled() || !residual.requires_grad() {
        return Ok(x);
    }
    let jacobian = jacobian_at(|t| (op.action)(t), &x, false)?;
    ImplicitRule {
        op: OP,
        jacobian,
        solve: Arc::new(tangent_solve),
        transpose: Arc::new(transpose_solve),
        options,
    }
    .attach(x, &residual)
}
