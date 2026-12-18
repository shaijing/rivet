//! Lower verified tensor SSA into a fresh native StableHLO module.
use super::{FrozenProgram, Program, Step, dialect::scalar_bits, invalid};
use crate::{DType, Error, OpId, OpParams, OpScalar, Result, Tensor, TensorSpec};
use half::{bf16, f16};
use pliron::{
    basic_block::BasicBlock,
    context::{Context, Ptr},
    op::Op,
    printable::Printable,
    r#type::{TypeHandle, Typed},
    value::Value,
};
use stablehlo::{
    attributes::{ComparisonDirection as Dir, ComparisonKind, DotDimensionNumbersAttr},
    ops::*,
    types::{ElementType, TensorType, function_type, tensor},
    verification::verify_module_fast,
};

fn element(d: DType) -> ElementType {
    match d {
        DType::U8 => ElementType::Ui8,
        DType::U32 => ElementType::Ui32,
        DType::I16 => ElementType::I16,
        DType::I32 => ElementType::I32,
        DType::I64 => ElementType::I64,
        DType::BF16 => ElementType::Bf16,
        DType::F16 => ElementType::F16,
        DType::F32 => ElementType::F32,
        DType::F64 => ElementType::F64,
    }
}

fn capture(x: &Tensor) -> Result<Vec<u64>> {
    let x = x.cpu()?;
    macro_rules! read {
        ($ty:ty,$kind:ident) => {
            if x.dtype() == DType::$kind {
                return Ok(x
                    .to_vec::<$ty>()?
                    .into_iter()
                    .map(|v| scalar_bits(OpScalar::$kind(v)))
                    .collect());
            }
        };
    }
    crate::tensor::for_each_dtype!(read);
    Err(invalid("unsupported StableHLO constant dtype"))
}

pub(crate) const fn factor_target(id: OpId, target: LoweringTarget) -> Option<&'static str> {
    Some(match (id, target) {
        (OpId::Cholesky, LoweringTarget::Cpu) => "rivet_cpu_potrf_v1",
        (OpId::Cholesky, LoweringTarget::Cuda) => "rivet_cuda_potrf_v1",
        (OpId::Lu, LoweringTarget::Cpu) => "rivet_cpu_getrf_v1",
        (OpId::Lu, LoweringTarget::Cuda) => "rivet_cuda_getrf_v1",
        (OpId::Qr, LoweringTarget::Cpu) => "rivet_cpu_geqrf_v1",
        (OpId::Qr, LoweringTarget::Cuda) => "rivet_cuda_geqrf_v1",
        (OpId::Svd, LoweringTarget::Cpu) => "rivet_cpu_gesvd_v1",
        (OpId::Svd, LoweringTarget::Cuda) => "rivet_cuda_gesvd_v1",
        (OpId::Eigh, LoweringTarget::Cpu) => "rivet_cpu_syev_v1",
        (OpId::Eigh, LoweringTarget::Cuda) => "rivet_cuda_syev_v1",
        _ => return None,
    })
}
pub(crate) const TRSM_TARGET: &str = "rivet_cpu_trsm_v1";
pub(crate) const CUDA_TRSM_TARGET: &str = "rivet_cuda_trsm_v1";

/// Selects which platform-specific operations may appear in exported StableHLO.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum LoweringTarget {
    #[default]
    Portable,
    Cpu,
    Cuda,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LoweringContext {
    pub target: LoweringTarget,
}
impl LoweringContext {
    pub fn for_location(location: crate::DeviceLocation) -> Self {
        Self {
            target: match location {
                crate::DeviceLocation::Cpu => LoweringTarget::Cpu,
                crate::DeviceLocation::Cuda(_) => LoweringTarget::Cuda,
            },
        }
    }
}

impl Program {
    /// Verify and lower this function to self-contained StableHLO MLIR text.
    pub fn stablehlo_ir(&self) -> Result<String> {
        self.stablehlo_ir_with(Default::default())
    }
    pub fn stablehlo_ir_with(&self, lowering: LoweringContext) -> Result<String> {
        self.freeze()?.stablehlo_ir_with(lowering)
    }
}
impl FrozenProgram {
    /// Export the static function with captured values embedded as dense constants.
    pub fn stablehlo_ir(&self) -> Result<String> {
        self.stablehlo_ir_with(Default::default())
    }
    pub fn stablehlo_ir_with(&self, lowering: LoweringContext) -> Result<String> {
        let mut ctx = Context::new();
        let module = ModuleOp::new(&mut ctx);
        let shapes = self
            .specs
            .iter()
            .map(|s| {
                s.dims()
                    .iter()
                    .map(|&d| {
                        i64::try_from(d).map_err(|_| invalid("StableHLO dimension exceeds i64"))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let types: Vec<_> = self
            .specs
            .iter()
            .zip(&shapes)
            .map(|(s, d)| tensor(&ctx, d, element(s.dtype)))
            .collect();
        let signature = function_type(
            &ctx,
            types[..self.inputs].to_vec(),
            self.outputs.iter().map(|&i| types[i]).collect(),
        );
        let (func, block) = main_func(&mut ctx, &module, signature)?;
        let mut values = vec![None; types.len()];
        for (slot, arg) in values.iter_mut().zip(func.arguments(&ctx)) {
            *slot = Some(arg)
        }
        let mut b = Lower {
            ctx: &mut ctx,
            block,
        };
        for (i, x) in &self.constants {
            let bits = capture(x)?;
            let op = ConstantOp::new(b.ctx, types[*i], bits, false);
            values[*i] = Some(b.push(op));
        }
        let read = |v: Option<Value>| v.ok_or_else(|| invalid("unbound StableHLO value"));
        for step in &self.steps {
            // A split of an empty axis can have no result slots.
            if step.results.is_empty() {
                continue;
            }
            let args = step
                .inputs
                .iter()
                .map(|&i| read(values[i]))
                .collect::<Result<Vec<_>>>()?;
            let i = step.results.start;
            let spec = &self.specs[step.inputs[0]];
            if let Some(target) = factor_target(step.op, lowering.target) {
                if !matches!(spec.dtype, DType::F32 | DType::F64) {
                    return Err(invalid("factorization requires f32 or f64"));
                }
                let slots = step.results.clone();
                let ranks = shapes[slots.clone()]
                    .iter()
                    .map(Vec::len)
                    .collect::<Vec<_>>();
                // cuSOLVER is column-major. For wide SVD, solve A^T in
                // column-major order, swapping the two vector outputs.
                let input = &shapes[step.inputs[0]];
                let column_major = lowering.target == LoweringTarget::Cuda
                    && !(step.op == OpId::Svd && input[0] < input[1]);
                let results = b.ffi_call(
                    target,
                    args,
                    &[2],
                    &types[slots.clone()],
                    &ranks,
                    linalg::CallLayout::Matrix { column_major },
                );
                for (slot, result) in slots.zip(results) {
                    values[slot] = Some(result);
                }
                continue;
            }
            let (first, second) = match step.op {
                OpId::TriangularSolve
                | OpId::TriangularSolveWithOptions
                | OpId::BatchTriangularSolve
                | OpId::BatchTriangularSolveVector => (
                    b.triangular_solve(step, &args, &shapes, spec.dtype, lowering)?,
                    None,
                ),
                OpId::Cummin | OpId::Cummax | OpId::Cumsum | OpId::Cumprod => {
                    b.scan(step, args[0], spec, &shapes[step.inputs[0]])?
                }
                OpId::Var
                | OpId::Std
                | OpId::VarMean
                | OpId::StdMean
                | OpId::VarDims
                | OpId::StdDims
                | OpId::StdKeepdim
                | OpId::VarKeepdim
                | OpId::VarMeanDims
                | OpId::StdMeanDims
                | OpId::LogSumExp
                | OpId::LogSumExpDims
                | OpId::LogSumExpKeepdim
                | OpId::ArgMax
                | OpId::ArgMin
                | OpId::ArgMaxKeepdim
                | OpId::ArgMinKeepdim
                | OpId::Norm => {
                    b.statistics(step, args[0], spec, &shapes[step.inputs[0]], types[i])?
                }
                _ => (b.lower(step, &args, &shapes, types[i], &self.specs)?, None),
            };
            if step.results.len() != 1 + usize::from(second.is_some()) {
                return Err(invalid("StableHLO result arity mismatch"));
            }
            for (slot, value) in step
                .results
                .clone()
                .zip(std::iter::once(first).chain(second))
            {
                if value.get_type(b.ctx) != types[slot] {
                    return Err(Error::Ir(format!(
                        "StableHLO result mismatch for {}",
                        step.op
                    )));
                }
                values[slot] = Some(value);
            }
        }
        let outputs = self
            .outputs
            .iter()
            .map(|&i| read(values[i]))
            .collect::<Result<_>>()?;
        export(&mut ctx, &module, block, outputs)
    }
}

fn main_func(
    ctx: &mut Context,
    module: &ModuleOp,
    signature: TypeHandle,
) -> Result<(FuncOp, Ptr<BasicBlock>)> {
    let func = FuncOp::new(ctx, "main".into(), signature)
        .map_err(|e| Error::Ir(e.disp(ctx).to_string()))?;
    let block = func
        .entry_block(ctx)
        .ok_or_else(|| invalid("missing StableHLO entry"))?;
    let body = module
        .body_block(ctx)
        .ok_or_else(|| invalid("missing StableHLO module body"))?;
    func.get_operation().insert_at_back(body, ctx);
    Ok((func, block))
}

fn export(
    ctx: &mut Context,
    module: &ModuleOp,
    block: Ptr<BasicBlock>,
    outputs: Vec<Value>,
) -> Result<String> {
    ReturnOp::new_many(ctx, outputs)
        .get_operation()
        .insert_at_back(block, ctx);
    verify_module_fast(ctx, module.get_operation())
        .map_err(|e| Error::Ir(format!("StableHLO verification: {}", e.disp(ctx))))?;
    stablehlo::mlir::export(ctx, module).map_err(|e| Error::Ir(format!("StableHLO export: {e}")))
}

struct Lower<'a> {
    ctx: &'a mut Context,
    block: Ptr<BasicBlock>,
}

// Construct first so the operation's mutable context borrow ends before insertion.
macro_rules! emit {
    ($b:ident,$op:ident,$($arg:expr),+) => {{
        let op=$op::new($b.ctx,$($arg),+);
        $b.push(op)
    }}
}
impl Lower<'_> {
    fn push(&self, op: impl Op) -> Value {
        let ptr = op.get_operation();
        ptr.insert_at_back(self.block, self.ctx);
        ptr.deref(self.ctx).get_result(0)
    }
    fn number(&mut self, ty: TypeHandle, d: DType, n: f64) -> Value {
        let bits = match d {
            DType::F64 => n.to_bits(),
            DType::F32 => (n as f32).to_bits() as u64,
            DType::BF16 => bf16::from_f64(n).to_bits() as u64,
            DType::F16 => f16::from_f64(n).to_bits() as u64,
            _ => n as i64 as u64,
        };
        self.splat(ty, bits)
    }
    fn splat(&mut self, ty: TypeHandle, bits: u64) -> Value {
        // Empty dense tensors must have an empty payload, even for a scalar op.
        let empty = ty
            .deref(self.ctx)
            .downcast_ref::<TensorType>()
            .is_some_and(|t| t.dimensions.contains(&0));
        let data = if empty { vec![] } else { vec![bits] };
        emit!(self, ConstantOp, ty, data, !empty)
    }
    fn broadcast(&mut self, x: Value, from: &[i64], to: &[i64], d: DType) -> Result<Value> {
        if from == to {
            return Ok(x);
        }
        let start = to
            .len()
            .checked_sub(from.len())
            .ok_or_else(|| invalid("StableHLO broadcast rank mismatch"))?;
        let ty = tensor(self.ctx, to, element(d));
        Ok(emit!(
            self,
            BroadcastInDimOp,
            x,
            ty,
            (start..to.len()).collect()
        ))
    }
    fn lower(
        &mut self,
        s: &Step,
        args: &[Value],
        shapes: &[Vec<i64>],
        ty: TypeHandle,
        specs: &[TensorSpec],
    ) -> Result<Value> {
        use OpId::*;
        let spec = &specs[s.inputs[0]];
        let d = spec.dtype;
        let shape = |n: usize| shapes[s.inputs[n]].as_slice();
        let input = shape(0);
        let out = &shapes[s.results.start];
        let x = args[0];
        let rank = input.len();
        let unsupported = || {
            Error::Ir(format!(
                "StableHLO lowering unsupported for rivet.{} ({d:?})",
                s.op
            ))
        };
        let float = d.is_float();
        Ok(match s.op {
            Cholesky => emit!(self, CholeskyOp, x, ty, true),
            Tril | Triu => {
                let OpParams::Offset(offset) = s.params else {
                    return Err(unsupported());
                };
                let idx = tensor(self.ctx, input, ElementType::I64);
                let row = emit!(self, IotaOp, idx, rank - 2);
                let col = emit!(self, IotaOp, idx, rank - 1);
                let delta = emit!(self, SubtractOp, col, row, idx);
                let limit = self.splat(idx, offset as u64);
                let keep = self.cmp(
                    delta,
                    limit,
                    DType::I64,
                    if s.op == Tril { Dir::Le } else { Dir::Ge },
                )?;
                let zero = self.splat(ty, 0);
                emit!(self, SelectOp, keep, x, zero, ty)
            }
            Narrow => {
                let OpParams::Narrow { dim, start, len } = s.params else {
                    return Err(unsupported());
                };
                let mut starts = vec![0; rank];
                let mut limits = input.iter().map(|&n| n as u64).collect::<Vec<_>>();
                starts[dim as usize] = start as u64;
                limits[dim as usize] = (start + len) as u64;
                emit!(self, SliceOp, x, ty, starts, limits, vec![1; rank])
            }
            PadWithZeros => {
                let OpParams::PadAxis { dim, left, right } = s.params else {
                    return Err(unsupported());
                };
                let (mut low, mut high) = (vec![0; rank], vec![0; rank]);
                low[dim as usize] = left as i64;
                high[dim as usize] = right as i64;
                let scalar = tensor(self.ctx, &[], element(d));
                let zero = self.splat(scalar, 0);
                emit!(self, PadOp, x, zero, ty, low, high, vec![0; rank])
            }
            Copy | Contiguous | ForceContiguous => x,
            Cast => emit!(self, ConvertOp, x, ty),
            Flatten | FlattenAll | FlattenFrom | FlattenTo | View | ViewInfer | Reshape
            | ReshapeInfer | Squeeze | Unsqueeze => emit!(self, ReshapeOp, x, ty),
            BroadcastAs | BroadcastLeft => self.broadcast(x, input, out, d)?,
            Transpose | Permute | T => {
                let mut p: Vec<_> = (0..rank).collect();
                if s.op == T {
                    p.swap(rank - 2, rank - 1)
                } else if let OpParams::Dims(axes) = &s.params {
                    let axes = axes
                        .iter()
                        .map(|&a| crate::tensor::resolve_axis(a, rank))
                        .collect::<Result<Vec<_>>>()?;
                    if s.op == Transpose {
                        p.swap(axes[0], axes[1])
                    } else {
                        p = axes
                    }
                } else {
                    return Err(unsupported());
                }
                emit!(self, TransposeOp, x, ty, p)
            }
            Matmul | BroadcastMatmul | Mv | Dot => {
                let batch = out.len().saturating_sub(2);
                let mut pair = [x, args[1]];
                if batch > 0 {
                    for (i, v) in pair.iter_mut().enumerate() {
                        let a = shape(i);
                        let target = [&out[..batch], &a[a.len() - 2..]].concat();
                        *v = self.broadcast(*v, a, &target, d)?;
                    }
                }
                let dims = DotDimensionNumbersAttr {
                    lhs_batching_dimensions: (0..batch as i64).collect(),
                    rhs_batching_dimensions: (0..batch as i64).collect(),
                    lhs_contracting_dimensions: vec![if s.op == Dot {
                        0
                    } else {
                        batch as i64 + 1
                    }],
                    rhs_contracting_dimensions: vec![batch as i64],
                };
                emit!(self, DotGeneralOp, pair[0], pair[1], ty, dims)
            }
            ZerosLike => self.splat(ty, 0),
            OnesLike => self.number(ty, d, 1.),
            FullLike => {
                let OpParams::Scalar(value) = s.params else {
                    return Err(unsupported());
                };
                if value.dtype() != d {
                    return Err(unsupported());
                }
                self.splat(ty, scalar_bits(value))
            }
            Sin => emit!(self, SineOp, x, ty),
            Cos => emit!(self, CosineOp, x, ty),
            Tan => emit!(self, TanOp, x, ty),
            Tanh => emit!(self, TanhOp, x, ty),
            Sigmoid => emit!(self, LogisticOp, x, ty),
            Exp => emit!(self, ExponentialOp, x, ty),
            Log => emit!(self, LogOp, x, ty),
            Log1p => emit!(self, LogPlusOneOp, x, ty),
            Expm1 => emit!(self, ExponentialMinusOneOp, x, ty),
            Sqrt => emit!(self, SqrtOp, x, ty),
            Rsqrt => emit!(self, RsqrtOp, x, ty),
            Neg => emit!(self, NegateOp, x, ty),
            Abs => emit!(self, AbsOp, x, ty),
            Ceil => emit!(self, CeilOp, x, ty),
            Floor => emit!(self, FloorOp, x, ty),
            Square => emit!(self, MultiplyOp, x, x, ty),
            Relu => {
                let zero = self.number(ty, d, 0.);
                emit!(self, MaximumOp, x, zero, ty)
            }
            Recip if float => {
                let one = self.number(ty, d, 1.);
                emit!(self, DivideOp, one, x, ty)
            }
            Silu => {
                let y = emit!(self, LogisticOp, x, ty);
                emit!(self, MultiplyOp, x, y, ty)
            }
            Gelu if float => {
                let half = self.number(ty, d, 0.5);
                let one = self.number(ty, d, 1.);
                let c = self.number(ty, d, 0.044715);
                let k = self.number(ty, d, std::f64::consts::FRAC_2_PI.sqrt());
                let sq = emit!(self, MultiplyOp, x, x, ty);
                let t = emit!(self, MultiplyOp, sq, c, ty);
                let t = emit!(self, AddOp, t, one, ty);
                let kx = emit!(self, MultiplyOp, x, k, ty);
                let t = emit!(self, MultiplyOp, t, kx, ty);
                let t = emit!(self, TanhOp, t, ty);
                let t = emit!(self, AddOp, t, one, ty);
                let h = emit!(self, MultiplyOp, x, half, ty);
                emit!(self, MultiplyOp, h, t, ty)
            }
            Affine if float => {
                let OpParams::Affine { mul, add } = s.params else {
                    return Err(unsupported());
                };
                let m = self.number(ty, d, mul);
                let a = self.number(ty, d, add);
                let y = emit!(self, MultiplyOp, x, m, ty);
                emit!(self, AddOp, y, a, ty)
            }
            Add | AddScalar | BroadcastAdd | Sub | SubScalar | BroadcastSub | Mul | MulScalar
            | BroadcastMul | Div | DivScalar | BroadcastDiv | Minimum | MinimumScalar
            | BroadcastMinimum | Maximum | MaximumScalar | BroadcastMaximum | Pow | Powf
            | BroadcastPow | Atan2 | Atan2Scalar => {
                let x = self.broadcast(x, input, out, d)?;
                let y = match s.params {
                    OpParams::Scalar(v) if v.dtype() == d => self.splat(ty, scalar_bits(v)),
                    OpParams::Scalar(OpScalar::F64(n)) if float => self.number(ty, d, n),
                    OpParams::None => self.broadcast(args[1], shape(1), out, d)?,
                    _ => return Err(unsupported()),
                };
                match s.op {
                    Add | AddScalar | BroadcastAdd => emit!(self, AddOp, x, y, ty),
                    Sub | SubScalar | BroadcastSub => emit!(self, SubtractOp, x, y, ty),
                    Mul | MulScalar | BroadcastMul => emit!(self, MultiplyOp, x, y, ty),
                    Div | DivScalar | BroadcastDiv if float => emit!(self, DivideOp, x, y, ty),
                    Minimum | MinimumScalar | BroadcastMinimum => emit!(self, MinimumOp, x, y, ty),
                    Maximum | MaximumScalar | BroadcastMaximum => emit!(self, MaximumOp, x, y, ty),
                    Pow | Powf | BroadcastPow => emit!(self, PowerOp, x, y, ty),
                    Atan2 | Atan2Scalar => emit!(self, Atan2Op, x, y, ty),
                    _ => return Err(unsupported()),
                }
            }
            Softmax | LogSoftmax | MaskedSoftmax if float => {
                let OpParams::Dim(axis) = s.params else {
                    return Err(unsupported());
                };
                let axis = crate::tensor::resolve_axis(axis, rank)?;
                let mask = if s.op == MaskedSoftmax {
                    Some(self.mask(args[1], shape(1), out)?)
                } else {
                    None
                };
                self.softmax(x, input, d, axis, mask, s.op == LogSoftmax)?
            }
            WhereCond => {
                let mask = self.mask(x, input, out)?;
                let dtype = specs[s.results.start].dtype;
                let a = self.broadcast(args[1], shape(1), out, dtype)?;
                let b = self.broadcast(args[2], shape(2), out, dtype)?;
                emit!(self, SelectOp, mask, a, b, ty)
            }
            Eq
            | Ne
            | Gt
            | Ge
            | Lt
            | Le
            | EqScalar
            | NeScalar
            | GtScalar
            | GeScalar
            | LtScalar
            | LeScalar
            | BitwiseAnd
            | BitwiseOr
            | BitwiseXor
            | BitwiseLeftShift
            | BitwiseRightShift
            | BitwiseAndScalar
            | BitwiseOrScalar
            | BitwiseXorScalar
            | BitwiseLeftShiftScalar
            | BitwiseRightShiftScalar
            | Remainder
            | RemainderScalar
            | Fmod
            | FmodScalar
            | FloorDivide
            | FloorDivideScalar
            | Hypot
            | HypotScalar
            | Powi => {
                let lhs = self.broadcast(x, input, out, d)?;
                let rhs = match s.params {
                    OpParams::Scalar(v) if v.dtype() == d => {
                        let bits = scalar_bits(v);
                        if matches!(s.op, BitwiseLeftShiftScalar | BitwiseRightShiftScalar)
                            && bits >= (d.size_in_bytes() * 8) as u64
                        {
                            return Err(invalid(
                                "shift count must be nonnegative and less than the element width",
                            ));
                        }
                        self.splat(lhs.get_type(self.ctx), bits)
                    }
                    OpParams::None => {
                        self.broadcast(args[1], shape(1), out, specs[s.inputs[1]].dtype)?
                    }
                    _ => return Err(unsupported()),
                };
                self.binary(s.op, lhs, rhs, d, ty)?
            }
            BitwiseNot if d.is_int() => emit!(self, NotOp, x, ty),
            Round | Trunc | Sign | Elu | LeakyRelu | Softplus | Asin | Acos | Atan | Sinh
            | Cosh | Asinh | Acosh | Atanh | Deg2Rad | Rad2Deg | Erf | GeluErf
                if float =>
            {
                self.math(s, x, d, ty)?
            }
            Sum | SumDims | SumKeepdim | SumAll | Prod | ProdDims | ProdKeepdim | ProdAll
            | Mean | MeanDims | MeanKeepdim | MeanAll | Max | MaxAll | MaxDims | MaxKeepdim
            | Min | MinAll | MinDims | MinKeepdim
                if float || !matches!(s.op, Mean | MeanAll | MeanDims | MeanKeepdim) =>
            {
                let axes = crate::tensor::ops::infer::reduction_plan(
                    s.op,
                    spec.dims(),
                    &s.params.infer_options(),
                )?
                .axes;
                let kind = match s.op {
                    Prod | ProdDims | ProdKeepdim | ProdAll => Prod,
                    Max | MaxAll | MaxDims | MaxKeepdim => Max,
                    Min | MinAll | MinDims | MinKeepdim => Min,
                    _ => Sum,
                };
                let mut y = self.reduce(x, input, d, &axes, kind)?;
                if y.get_type(self.ctx) != ty {
                    y = emit!(self, ReshapeOp, y, ty)
                }
                if matches!(s.op, Mean | MeanAll | MeanDims | MeanKeepdim) {
                    let count = self.number(ty, d, axes.iter().map(|&i| input[i] as f64).product());
                    y = emit!(self, DivideOp, y, count, ty)
                }
                y
            }
            _ => return Err(unsupported()),
        })
    }
    fn reduce(
        &mut self,
        x: Value,
        input: &[i64],
        d: DType,
        axes: &[usize],
        kind: OpId,
    ) -> Result<Value> {
        if axes.is_empty() {
            return Ok(x);
        }
        let scalar = tensor(self.ctx, &[], element(d));
        let init = self.identity(scalar, d, kind);
        let reduced: Vec<_> = input
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (!axes.contains(&i)).then_some(n))
            .collect();
        let ty = tensor(self.ctx, &reduced, element(d));
        let op = ReduceOp::new(
            self.ctx,
            vec![x],
            vec![init],
            vec![ty],
            axes.iter().map(|&a| a as u64).collect(),
        );
        let block = BasicBlock::new(self.ctx, None, vec![scalar, scalar]);
        block.insert_at_back(op.reducer_region(self.ctx), self.ctx);
        let a = block.deref(self.ctx).get_argument(0);
        let b = block.deref(self.ctx).get_argument(1);
        let mut inner = Lower {
            ctx: self.ctx,
            block,
        };
        let y = match kind {
            OpId::Prod => emit!(inner, MultiplyOp, a, b, scalar),
            OpId::Min => emit!(inner, MinimumOp, a, b, scalar),
            OpId::Max => emit!(inner, MaximumOp, a, b, scalar),
            _ => emit!(inner, AddOp, a, b, scalar),
        };
        // Some CPU vector reductions discard NaNs in min/max. Preserve them
        // explicitly so argmin/argmax can choose the first NaN on every device.
        let y = if d.is_float() && matches!(kind, OpId::Min | OpId::Max) {
            let a_nan = inner.cmp(a, a, d, Dir::Ne)?;
            let b_nan = inner.cmp(b, b, d, Dir::Ne)?;
            let y = emit!(inner, SelectOp, b_nan, b, y, scalar);
            emit!(inner, SelectOp, a_nan, a, y, scalar)
        } else {
            y
        };
        ReturnOp::new(self.ctx, y)
            .get_operation()
            .insert_at_back(block, self.ctx);
        Ok(self.push(op))
    }
}

#[cfg(feature = "xla")]
mod view;
#[cfg(feature = "xla")]
pub(crate) use view::view_module;

mod linalg;
mod math;
mod reduction;
