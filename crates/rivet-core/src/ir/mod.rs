//! Functional single-assignment programs over typed array primitives.
pub use crate::ops::{OpKind, OpSchema};
mod ad;
pub(crate) mod linear;
pub mod portable;
use linear::{ArenaId, ValueId};
pub use linear::{
    CustomDerivative, ExprLinearMap, LinearBatchStats, LinearMap, LinearizedProgram, RematPolicy,
    VerifiedLinearProgram, hessian_expr, hvp_expr, linear_transpose_expr, linearize_expr,
    transpose,
};
mod backend;
pub use backend::lowering::LoweringRule;
mod cache;
mod semantic;
pub use backend::{BackendExecutable, BackendRegistry, BackendTarget, CompilerBackend};
mod codegen;
mod compiled;
#[cfg(feature = "nvidia-cuda")]
mod cuda;
#[cfg(feature = "nvidia-cuda")]
pub use cuda::{CudaLinearMap, CudaLinearizedProgram, CudaMesh, CudaMeshProgram, CudaProgram};
mod native;
pub use cache::{Jit, StaticJit, jit, jit_with_static};
pub use compiled::CompiledProgram;
pub(crate) use compiled::CompiledRule;
pub(crate) mod batch;
pub(crate) mod jet;
pub use jet::{jet, jet2};
mod effects;
pub use effects::ProgramEffect;
mod branch;
mod loops;
pub use branch::{Branch, branch_index, cond, switch};
mod array;
mod convolution;
mod dense;
mod grid;
pub use dense::MatrixFunction;
mod contractions;
mod optimize;
mod ordering;
mod probabilities;
mod recipes;
mod residual;
mod spatial;
mod spectral;
mod statistics;
mod vector;
pub use residual::{RematCost, ResidualInfo, ResidualSchema, ResidualSource};
mod partial;
pub use partial::{OutputMapping, PartialEvalPolicy, PartialEvalResult, partial_eval};
mod staging;
pub use staging::{
    FrozenBuilder, FrozenProgram, IrLinearization, OpId, OperationInfo, Producer, StatefulProgram,
    ValueId as FrozenValueId, ValueInfo,
};
mod symbolic;
pub use symbolic::{AbstractEvaluation, SymbolicProgram};
mod types;
pub use types::*;
mod primitive;
mod random;
mod registry;
mod remat;
pub use linear::index::IndexAction;
pub use primitive::Primitive;
pub use random::RandomDraw;
pub use registry::{
    AbstractEvalRule, BatchingRule, BuiltinRule, EffectRule, JetRule, LinearizeRule,
    OperationCapability, PartialEvalRule, PrimitiveCapability, PrimitiveDefinition, PrimitiveId,
    PrimitiveRef, PrimitiveRegistry, PrimitiveRule, PrimitiveTangent, PrimitiveTransform,
};

use crate::autograd::TransformError;
use crate::{DType, Device, Error, Result, Shape, Tensor};
use staging::trace::Trace;
use std::sync::{Arc, Mutex, OnceLock, Weak};

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument {
        op: "make_ir",
        reason,
    }
}

/// An array's abstract value, with no allocated storage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorSpec {
    pub shape: Shape,
    pub dtype: DType,
    pub device: Device,
}
impl TensorSpec {
    pub fn new(shape: impl Into<Shape>, dtype: DType, device: Device) -> Result<Self> {
        let shape = shape.into();
        shape
            .checked_elem_count()?
            .checked_mul(dtype.size_in_bytes())
            .ok_or(Error::ShapeElementCountOverflow)?;
        Ok(Self {
            shape,
            dtype,
            device,
        })
    }
    pub fn of(t: &Tensor) -> Self {
        Self {
            shape: t.shape().clone(),
            dtype: t.dtype(),
            device: t.device().clone(),
        }
    }
    fn check(&self, t: &Tensor) -> Result<()> {
        if t.dtype() != self.dtype {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype,
                rhs: t.dtype(),
            });
        }
        if !self.device.same_device(t.device()) {
            return Err(Error::DeviceMismatch);
        }
        if t.shape() != &self.shape {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.shape.dims().to_vec(),
                rhs: t.dims().to_vec(),
            });
        }
        Ok(())
    }
}

/// An operation and its SSA result IDs. The legacy spec describes result zero.
/// See Program::values for the complete signature.
#[derive(Clone, Debug)]
pub struct Instruction {
    pub results: Vec<usize>,
    pub op: Primitive,
    pub args: Vec<usize>,
    pub spec: TensorSpec,
}

/// An immutable program independent of its originating closure.
#[derive(Clone, Debug)]
pub struct Program {
    body: Arc<BoundBlock>,
    execution: FrozenProgram,
    inspection: Arc<OnceLock<Vec<Instruction>>>,
}
type BoundBlock = crate::ir::portable::FrozenBlock<Primitive, TensorSpec>;
type Definition = crate::ir::portable::BoundStep<Primitive, TensorSpec>;

/// A value that can be used only in the invocation that created it.
#[derive(Clone, Debug)]
pub struct Expr {
    trace: Weak<Mutex<Option<Trace>>>,
    id: ValueId,
    inputs: Arc<[TensorSpec]>,
    spec: TensorSpec,
}

macro_rules! unary {
    ($($name:ident=>$op:ident),*) => {$(
        pub fn $name(&self)->Result<Self>{self.bind(Primitive::$op,&[self])}
    )*};
}
macro_rules! binary {
    ($($name:ident=>$op:ident),*) => {$(
        pub fn $name(&self,rhs:&Self)->Result<Self>{
            let op=Primitive::$op;
            if matches!(op,Primitive::Add|Primitive::Sub|Primitive::Mul|Primitive::Div){
                if self.spec.dtype.is_int() && self.spec.shape.rank()==0 && rhs.spec.dtype.is_float(){return rhs.bind(op,&[&self.to_dtype(rhs.spec.dtype)?,rhs])}
                if rhs.spec.dtype.is_int() && rhs.spec.shape.rank()==0 && self.spec.dtype.is_float(){return self.bind(op,&[self,&rhs.to_dtype(self.spec.dtype)?])}
            }
            self.bind(op,&[self,rhs])
        }
    )*};
}

impl Expr {
    pub(super) fn check_scan_peer(&self, other: &Self) -> Result<()> {
        if !self.trace.ptr_eq(&other.trace) || self.trace.upgrade().is_none() {
            return Err(invalid("expected a live expression from the same trace"));
        }
        Ok(())
    }
    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }
    pub fn id(&self) -> usize {
        self.id.1
    }
    pub fn bind(&self, op: Primitive, args: &[&Self]) -> Result<Self> {
        if let Some(anchor) = loops::lifted(self) {
            let lifted = args
                .iter()
                .map(|x| loops::lifted(x).unwrap_or_else(|| (*x).clone()))
                .collect::<Vec<_>>();
            return anchor.bind(op, &lifted.iter().collect::<Vec<_>>());
        }
        let owner = self
            .trace
            .upgrade()
            .ok_or_else(|| invalid("expression escaped its trace"))?;
        if args
            .iter()
            .any(|x| x.id.0 != self.id.0 || !x.trace.ptr_eq(&self.trace))
        {
            let lifted = args
                .iter()
                .map(|x| loops::lifted(x).unwrap_or_else(|| (*x).clone()))
                .collect::<Vec<_>>();
            if lifted.iter().all(|x| x.trace.ptr_eq(&self.trace)) {
                return self.bind(op, &lifted.iter().collect::<Vec<_>>());
            }
            return Err(invalid("expression belongs to a different trace"));
        }
        let spec = op.infer(&args.iter().map(|x| x.spec()).collect::<Vec<_>>())?;
        let mut guard = owner.lock().map_err(|_| invalid("trace lock poisoned"))?;
        let builder = guard
            .as_mut()
            .ok_or_else(|| invalid("trace already closed"))?;
        let operands = args.iter().map(|x| x.id()).collect::<Vec<_>>();
        let id = builder.push(op, &operands, &spec)?;
        Ok(Self {
            trace: self.trace.clone(),
            id: ValueId(self.id.0, id),
            inputs: self.inputs.clone(),
            spec,
        })
    }
    fn bind_many(&self, ops: &[Primitive], args: &[&Self]) -> Result<Vec<Self>> {
        for arg in args {
            self.check_scan_peer(arg)?;
        }
        let operands = args.iter().map(|x| x.id()).collect::<Vec<_>>();
        let inputs = args.iter().map(|x| x.spec()).collect::<Vec<_>>();
        let specs = ops
            .iter()
            .map(|op| op.infer(&inputs))
            .collect::<Result<Vec<_>>>()?;
        let owner = self
            .trace
            .upgrade()
            .ok_or_else(|| invalid("expression escaped its trace"))?;
        let mut guard = owner.lock().map_err(|_| invalid("trace lock poisoned"))?;
        let trace = guard
            .as_mut()
            .ok_or_else(|| invalid("trace already closed"))?;
        let ids = trace.push_many(ops, &operands, &specs)?;
        Ok(ids
            .into_iter()
            .zip(specs)
            .map(|(id, spec)| Self {
                trace: self.trace.clone(),
                id: ValueId(self.id.0, id),
                inputs: self.inputs.clone(),
                spec,
            })
            .collect())
    }
    /// Capture an untracked constant in the innermost active SSA trace.
    pub fn capture(value: &Tensor) -> Result<Self> {
        TRACING.with_borrow(|t| {
            t.as_ref()
                .ok_or_else(|| invalid("capture requires a live trace"))?
                .constant(value)
        })
    }
    pub fn constant(&self, value: &Tensor) -> Result<Self> {
        self.bind(Primitive::Constant(value.clone()), &[])
    }
    pub fn scalar(&self, value: f64) -> Result<Self> {
        if self.spec.dtype.is_int() {
            if value.fract() != 0. || value.abs() >= 9007199254740992. {
                return Err(invalid("use integer() for exact integer literals"));
            }
            return self.integer(value as i64, self.spec.dtype);
        }
        self.bind(Primitive::Scalar(value, self.spec.dtype), &[])
    }
    unary!(neg=>Neg,sin=>Sin,cos=>Cos,exp=>Exp,log=>Log,sqrt=>Sqrt,tanh=>Tanh,sigmoid=>Sigmoid,stop_gradient=>StopGradient);
    binary!(add=>Add,sub=>Sub,mul=>Mul,div=>Div,pow=>Pow,atan2=>Atan2,hypot=>Hypot,matmul=>Matmul);
    pub fn atan2_scalar(&self, value: f64) -> Result<Self> {
        self.atan2(&self.scalar(value)?)
    }
    pub fn hypot_scalar(&self, value: f64) -> Result<Self> {
        self.hypot(&self.scalar(value)?)
    }
    unary!(abs=>Abs, floor=>Floor, contiguous=>Contiguous, force_contiguous=>ForceContiguous, copy=>Copy);
    unary!(log1p=>Log1p,expm1=>Expm1,asin=>Asin,acos=>Acos,atan=>Atan,sinh=>Sinh,cosh=>Cosh,asinh=>Asinh,acosh=>Acosh,atanh=>Atanh,deg2rad=>Deg2Rad,rad2deg=>Rad2Deg,softplus=>Softplus);
    binary!(eq=>Eq,ne=>Ne,le=>Le,ge=>Ge,minimum=>Minimum,maximum=>Maximum);
    pub fn where_cond(&self, yes: &Self, no: &Self) -> Result<Self> {
        let mask = if self.spec.dtype == DType::U8 && yes.spec.dtype != DType::U8 {
            self.to_dtype(yes.spec.dtype)?
        } else {
            self.clone()
        };
        mask.bind(Primitive::WhereCond, &[&mask, yes, no])
    }
    pub fn gt(&self, rhs: &Self) -> Result<Self> {
        rhs.lt(self)
    }
    pub fn tan(&self) -> Result<Self> {
        self.sin()?.div(&self.cos()?)
    }
    pub fn relu(&self) -> Result<Self> {
        let zero = self.scalar(0.)?;
        let nonpositive = self.lt(&zero)?.where_cond(&zero, &self.stop_gradient()?)?;
        self.gt(&zero)?.where_cond(self, &nonpositive)
    }
    pub fn leaky_relu(&self, negative_slope: f64) -> Result<Self> {
        if negative_slope == 0. {
            return self.relu();
        }
        let zero = self.scalar(0.)?;
        self.gt(&zero)?
            .where_cond(self, &self.mul(&self.scalar(negative_slope)?)?)
    }
    // The limits at +/-infinity are identity and negative zero. Evaluate
    // the regular branch at finite inputs to avoid inf*0 in its pullback.
    fn gated(&self, regular: impl FnOnce(&Self) -> Result<Self>) -> Result<Self> {
        if !self.spec.dtype.is_float() {
            return Err(invalid("expected floating-point input"));
        }
        let x = self.to_dtype(DType::F64)?;
        let infinite = x.abs()?.eq(&x.scalar(f64::INFINITY)?)?;
        let zero = x.scalar(-0.)?;
        let limit = x.gt(&zero)?.where_cond(&x, &zero)?;
        let finite = infinite.where_cond(&zero, &x)?;
        infinite
            .where_cond(&limit, &regular(&finite)?)?
            .to_dtype(self.spec.dtype)
    }
    pub fn silu(&self) -> Result<Self> {
        self.gated(|x| x.mul(&x.sigmoid()?))
    }
    pub fn gelu(&self) -> Result<Self> {
        self.gated(|x| {
            let one = x.scalar(1.)?;
            let poly = one.add(&x.mul(&x.scalar(0.044715)?)?.mul(x)?)?;
            let gate = x
                .mul(&x.scalar(std::f64::consts::FRAC_2_PI.sqrt())?)?
                .mul(&poly)?
                .tanh()?;
            x.mul(&x.scalar(0.5)?)?.mul(&one.add(&gate)?)
        })
    }
    pub fn recip(&self) -> Result<Self> {
        self.scalar(1.0)?.div(self)
    }
    pub fn rsqrt(&self) -> Result<Self> {
        self.sqrt()?.recip()
    }
    /// Use erfc rather than 1 + erf to retain the negative tail.
    pub fn gelu_erf(&self) -> Result<Self> {
        self.gated(|x| {
            let tail = x
                .mul(&x.scalar(-std::f64::consts::FRAC_1_SQRT_2)?)?
                .erfc()?;
            x.mul(&x.scalar(0.5)?)?.mul(&tail)
        })
    }
    pub fn square(&self) -> Result<Self> {
        self.mul(self)
    }
    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        self.bind(Primitive::Cast(dtype), &[self])
    }
    pub fn powf(&self, n: f64) -> Result<Self> {
        self.bind(Primitive::Powf(n), &[self])
    }
    pub fn sum(&self, axes: &[usize], keep: bool) -> Result<Self> {
        self.bind(Primitive::Sum(axes.to_vec(), keep), &[self])
    }
    pub fn min(&self, axes: &[usize], keep: bool) -> Result<Self> {
        self.bind(Primitive::Min(axes.to_vec(), keep), &[self])
    }
    pub fn max(&self, axes: &[usize], keep: bool) -> Result<Self> {
        self.bind(Primitive::Max(axes.to_vec(), keep), &[self])
    }
    pub fn mean(&self, axes: &[usize], keep: bool) -> Result<Self> {
        self.bind(Primitive::Mean(axes.to_vec(), keep), &[self])
    }
    pub fn sum_all(&self) -> Result<Self> {
        self.sum(&(0..self.spec.shape.rank()).collect::<Vec<_>>(), false)
    }
    pub fn mean_all(&self) -> Result<Self> {
        self.mean(&(0..self.spec.shape.rank()).collect::<Vec<_>>(), false)
    }
    pub fn reshape(&self, shape: impl Into<Shape>) -> Result<Self> {
        self.bind(Primitive::Reshape(shape.into()), &[self])
    }
    pub fn reshape_infer(&self, dims: &[i128]) -> Result<Self> {
        self.reshape(Shape::infer(dims, self.spec.shape.elem_count())?)
    }
    pub fn broadcast_as(&self, shape: impl Into<Shape>) -> Result<Self> {
        self.bind(Primitive::Broadcast(shape.into()), &[self])
    }
    pub fn index_select(&self, indexes: &Tensor, dim: usize) -> Result<Self> {
        let index = IndexAction::new(&self.spec.shape, indexes, dim, true)?;
        self.bind(Primitive::Index(index), &[self])
    }

    pub fn gather(&self, indexes: &Tensor, dim: usize) -> Result<Self> {
        let index = IndexAction::new(&self.spec.shape, indexes, dim, false)?;
        self.bind(Primitive::Index(index), &[self])
    }

    pub fn index_add(&self, indexes: &Tensor, source: &Self, dim: usize) -> Result<Self> {
        let index = IndexAction::new(&self.spec.shape, indexes, dim, true)?;
        self.bind(Primitive::IndexedAdd(index.transpose()), &[self, source])
    }

    pub fn scatter_add(&self, indexes: &Tensor, source: &Self, dim: usize) -> Result<Self> {
        let index = IndexAction::new(&self.spec.shape, indexes, dim, false)?;
        self.bind(Primitive::IndexedAdd(index.transpose()), &[self, source])
    }

    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        self.bind(Primitive::Permute(dims.to_vec()), &[self])
    }
    /// Decompose a broadcast, weighted squared difference and reduction.
    pub fn weighted_squared_error(&self, target: &Self, weight: &Self) -> Result<Self> {
        self.sub(target)?.square()?.mul(weight)?.sum_all()
    }
}

thread_local! {
    static TRACING: std::cell::RefCell<Option<Expr>> = const { std::cell::RefCell::new(None) };
}

/// Whether Rust is evaluating a callback on abstract arrays in this thread.
pub fn tracing_ir() -> bool {
    TRACING.with_borrow(Option::is_some)
}

/// Trace a fallible foreign callback without erasing its exception type.
pub fn try_make_ir<F, E>(
    f: F,
    inputs: &[TensorSpec],
) -> std::result::Result<Program, TransformError<E>>
where
    F: FnOnce(&[Expr]) -> std::result::Result<Vec<Expr>, E>,
{
    if inputs.is_empty() {
        return Err(invalid("expected at least one abstract input").into());
    }
    for input in inputs {
        TensorSpec::new(&input.shape, input.dtype, input.device.clone())?;
        if input.device.is_cuda() && !matches!(input.dtype, DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: "make_ir",
                dtype: input.dtype,
            }
            .into());
        }
    }
    let arena = ArenaId::fresh();
    let signature: Arc<[TensorSpec]> = inputs.into();
    let owner = Arc::new(Mutex::new(Some(Trace::new(inputs)?)));
    let trace = Arc::downgrade(&owner);
    let args = inputs
        .iter()
        .enumerate()
        .map(|(id, spec)| Expr {
            trace: trace.clone(),
            id: ValueId(arena, id),
            inputs: signature.clone(),
            spec: spec.clone(),
        })
        .collect::<Vec<_>>();
    let ys = {
        let _restore = std::mem::DropGuard::new(TRACING.replace(Some(args[0].clone())), |old| {
            TRACING.set(old)
        });
        crate::autograd::vmap::randomness::pure_trace(|| f(&args))?
    };
    if ys.iter().any(|x| !trace.ptr_eq(&x.trace)) {
        return Err(invalid("output belongs to another trace").into());
    }
    let builder = owner
        .lock()
        .map_err(|_| invalid("trace lock poisoned"))?
        .take()
        .ok_or_else(|| invalid("trace already closed"))?;
    let outputs = ys.iter().map(Expr::id).collect::<Vec<_>>();
    let program = builder.finish(inputs.to_vec(), &outputs)?;
    Ok(program)
}

pub fn make_ir(
    f: impl FnOnce(&[Expr]) -> Result<Vec<Expr>>,
    inputs: &[TensorSpec],
) -> Result<Program> {
    try_make_ir(f, inputs).map_err(|e| match e {
        TransformError::Core(e) | TransformError::Callback(e) => e,
    })
}
pub fn eval_shape(
    f: impl FnOnce(&[Expr]) -> Result<Vec<Expr>>,
    inputs: &[TensorSpec],
) -> Result<Vec<TensorSpec>> {
    Ok(make_ir(f, inputs)?.output_specs())
}

impl Program {
    /// Constants crossing into this program, indexed by their SSA value.
    pub fn residuals(&self) -> impl Iterator<Item = (usize, &Tensor)> {
        self.body
            .steps
            .iter()
            .enumerate()
            .filter_map(|(i, step)| match &step.op {
                Primitive::Constant(t) => Some((self.body.inputs.len() + i, t)),
                _ => None,
            })
    }
    pub fn inputs(&self) -> &[TensorSpec] {
        &self.body.inputs
    }
    fn groups(&self) -> impl DoubleEndedIterator<Item = &[Definition]> {
        let inputs = self.inputs().len();
        self.body.plan.steps.iter().map(move |op| {
            let start = op.results[0] - inputs;
            &self.body.steps[start..start + op.results.len()]
        })
    }
    pub fn instructions(&self) -> &[Instruction] {
        self.inspection.get_or_init(|| {
            self.operations()
                .zip(self.groups())
                .map(|(operation, group)| Instruction {
                    results: operation.results.clone(),
                    op: group[0].op.clone(),
                    args: operation.operands.clone(),
                    spec: group[0].spec.clone(),
                })
                .collect()
        })
    }
    pub fn outputs(&self) -> &[usize] {
        &self.body.outputs
    }
    pub fn output_specs(&self) -> Vec<TensorSpec> {
        self.body
            .outputs
            .iter()
            .map(|&i| self.spec(i).clone())
            .collect()
    }
    fn spec(&self, id: usize) -> &TensorSpec {
        if id < self.body.inputs.len() {
            &self.body.inputs[id]
        } else {
            &self.body.steps[id - self.body.inputs.len()].spec
        }
    }
    /// Execute each operation once on whole tensors. Caller inputs, captured
    /// constants and repeated outputs are shared by handle.
    pub fn run(&self, xs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.execution.run(xs)
    }

    /// Inline this program in another trace.
    pub fn replay(&self, xs: &[Expr]) -> Result<Vec<Expr>> {
        if xs.is_empty() {
            return Err(invalid("missing input expression"));
        }
        if !xs.iter().map(Expr::spec).eq(&self.body.inputs) {
            return Err(invalid("input specs differ"));
        }
        let values = self.replay_values(xs)?;
        Ok(self
            .body
            .outputs
            .iter()
            .map(|&i| values[i].clone())
            .collect())
    }
}
