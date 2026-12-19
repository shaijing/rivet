//! Lower verified tensor SSA into a fresh native StableHLO module.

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

use crate::ir::{FrozenProgram, Program, Step, dialect::scalar_bits, invalid};
use crate::{DType, Error, LoweringPlan, OpId, OpParams, OpScalar, Result, Tensor, TensorSpec};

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
    pub fn for_location(location: crate::Device) -> Result<Self> {
        Ok(Self {
            target: location
                .lowering_target()
                .ok_or(Error::UnsupportedBackendOperation {
                    op: "lower Host tensor",
                })?,
        })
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
    fn emit_steps(
        &self,
        b: &mut Lower<'_>,
        lowering: LoweringContext,
        shapes: &[Vec<i64>],
        types: &[TypeHandle],
        values: &mut [Option<Value>],
    ) -> Result<Vec<Value>> {
        for (i, x) in &self.constants {
            let bits = capture(x)?;
            let op = ConstantOp::new(b.ctx, types[*i], bits, false);
            values[*i] = Some(b.push(op));
        }
        let read = |v: Option<Value>| v.ok_or_else(|| invalid("unbound StableHLO value"));
        for step in &self.steps {
            // A split of an empty axis can have no result slots.
            if step.results().is_empty() {
                continue;
            }
            let args = step
                .inputs()
                .iter()
                .map(|&i| read(values[i]))
                .collect::<Result<Vec<_>>>()?;
            use crate::ir::control::Instruction;
            let step = match step {
                Instruction::Primitive(step) => step,
                Instruction::Region {
                    control, results, ..
                } => {
                    let out = b.control(control, &args, lowering)?;
                    for (i, v) in results.clone().zip(out) {
                        values[i] = Some(v);
                    }
                    continue;
                }
            };
            let def = step.op.primitive();
            let dtype = self.specs[step.inputs[0]].dtype;
            let plan = def.lowering_plan(lowering, dtype, false).ok_or_else(|| {
                Error::Ir(format!(
                    "StableHLO lowering unsupported for rivet.{} ({dtype:?}) on {:?}",
                    step.op, lowering.target
                ))
            })?;
            let registration = def
                .lowering
                .ok_or_else(|| invalid("missing primitive lowering"))?;
            let call = LoweringCall {
                b,
                step,
                args,
                shapes,
                types,
                specs: &self.specs,
                values,
                lowering,
                plan,
            };
            (registration.lower)(call)?;
        }
        self.outputs
            .iter()
            .map(|&i| read(values[i]))
            .collect::<Result<Vec<_>>>()
    }

    /// Export the static function with captured values embedded as dense constants.
    pub fn stablehlo_ir(&self) -> Result<String> {
        self.stablehlo_ir_with(Default::default())
    }
    pub fn stablehlo_ir_with(&self, lowering: LoweringContext) -> Result<String> {
        self.stablehlo_with_views(lowering, &Default::default())
    }

    /// Lower physical input views into the same module as their consumers.
    pub fn stablehlo_with_views(
        &self,
        lowering: LoweringContext,
        views: &crate::backend::xla::InputViews,
    ) -> Result<String> {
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
        let results = self.outputs.iter().map(|&i| types[i]).collect::<Vec<_>>();
        let mut arguments = types[..self.inputs].to_vec();
        let mut physical = Vec::with_capacity(views.0.len());
        for (i, source, layout) in &views.0 {
            if *i >= self.inputs || layout.as_ref().dims() != self.specs[*i].dims() {
                return Err(invalid("physical view does not match logical input"));
            }
            arguments[*i] = tensor(&ctx, &view::dims(source)?, element(self.specs[*i].dtype));
            let len = crate::Shape::from(source.as_slice()).checked_elem_count()?;
            layout.as_ref().validate_for_storage(len)?;
            let offset = crate::backend::xla::needs_offset(layout.as_ref(), len).then(|| {
                arguments.push(tensor(&ctx, &[], ElementType::I64));
                arguments.len() - 1
            });
            physical.push((*i, len, layout.as_ref(), offset));
        }
        let signature = function_type(&ctx, arguments.clone(), results);
        let (func, block) = main_func(&mut ctx, &module, signature)?;
        let mut values = vec![None; types.len()];
        let args = func.arguments(&ctx);
        for (slot, &arg) in values.iter_mut().zip(&args[..self.inputs]) {
            *slot = Some(arg)
        }
        let mut b = Lower {
            status: None,
            ctx: &mut ctx,
            block,
        };
        for (i, len, layout, offset) in physical {
            values[i] = Some(b.input_view(
                values[i].unwrap(),
                len,
                layout,
                &shapes[i],
                self.specs[i].dtype,
                offset.map(|index| args[index]),
            )?);
        }
        let mut outputs = self.emit_steps(&mut b, lowering, &shapes, &types, &mut values)?;
        // The emitters alone decide whether the module needs a status.
        // Finalize the signature once, after all checks have been combined.
        let checked = b.status.is_some();
        if let Some(status) = b.status {
            outputs.push(status);
            let results = outputs.iter().map(|v| v.get_type(b.ctx)).collect();
            let signature = function_type(b.ctx, arguments, results);
            func.set_attr_stablehlo_function_signature(
                b.ctx,
                pliron::builtin::attributes::TypeAttr::new(signature),
            );
        }
        let text = export(&mut ctx, &module, block, outputs)?;
        if checked {
            let body = text
                .strip_prefix("module {")
                .ok_or_else(|| invalid("unexpected module header"))?;
            Ok(format!("{}{body}", rivet_pjrt::CHECKED_MODULE))
        } else {
            Ok(text)
        }
    }
}

/// Borrowed operands and output slots for a single verified primitive.
/// All MLIR values stay inside the module builder's lifetime.
pub struct LoweringCall<'a, 'ctx> {
    b: &'a mut Lower<'ctx>,
    step: &'a Step,
    args: Vec<Value>,
    shapes: &'a [Vec<i64>],
    types: &'a [TypeHandle],
    specs: &'a [TensorSpec],
    values: &'a mut [Option<Value>],
    lowering: LoweringContext,
    plan: LoweringPlan,
}

impl LoweringCall<'_, '_> {
    pub(crate) fn split(self) -> Result<()> {
        let Self {
            b,
            step,
            args,
            shapes,
            types,
            values,
            ..
        } = self;
        let (OpParams::Split { dim, .. } | OpParams::SplitSizes { dim, .. }) = step.params else {
            return Err(invalid("expected split axis"));
        };
        let input = &shapes[step.inputs[0]];
        let axis = crate::tensor::resolve_axis(dim, input.len())?;
        let mut start = 0;
        for slot in step.results.clone() {
            let mut lo = vec![0; input.len()];
            let mut hi = input.iter().map(|&d| d as u64).collect::<Vec<_>>();
            lo[axis] = start;
            start += shapes[slot][axis] as u64;
            hi[axis] = start;
            let op = SliceOp::new(b.ctx, args[0], types[slot], lo, hi, vec![1; input.len()]);
            values[slot] = Some(b.push(op));
        }
        Ok(())
    }

    pub(crate) fn meshgrid(self) -> Result<()> {
        let Self {
            b,
            step,
            args,
            types,
            values,
            ..
        } = self;
        let xy = matches!(step.params, OpParams::GridIndexing(crate::GridIndexing::XY))
            && args.len() > 1;
        for (j, slot) in step.results.clone().enumerate() {
            let axis = if xy && j < 2 { 1 - j } else { j };
            values[slot] = Some(if step.op == OpId::CopyManyTo {
                args[j]
            } else {
                let op = BroadcastInDimOp::new(b.ctx, args[j], types[slot], vec![axis]);
                b.push(op)
            });
        }
        Ok(())
    }

    pub(crate) fn vendor_ffi(self, ffi: crate::VendorFfiRegistration) -> Result<()> {
        let LoweringPlan::VendorFfi(target) = self.plan else {
            return Err(invalid("expected vendor custom call"));
        };
        let Self {
            b,
            step,
            args,
            shapes,
            types,
            values,
            ..
        } = self;
        let slots = step.results.clone();
        let layout = if ffi.kernel.is_some() {
            linalg::CallLayout::RowMajor(super::pack(&step.params)?)
        } else {
            // cuSOLVER is column-major. For wide SVD solve A^T, swapping
            // the two vector outputs in the CUDA handler.
            let input = &shapes[step.inputs[0]];
            let column_major = self.lowering.target == LoweringTarget::Cuda
                && !(step.op == OpId::Svd && input[0] < input[1]);
            linalg::CallLayout::Matrix { column_major }
        };
        let inputs = step
            .inputs
            .iter()
            .map(|&j| shapes[j].len())
            .collect::<Vec<_>>();
        let outputs = shapes[slots.clone()]
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>();
        let results = b.ffi_call(
            target,
            args,
            &inputs,
            &types[slots.clone()],
            &outputs,
            layout,
        );
        for (slot, v) in slots.zip(results) {
            values[slot] = Some(v);
        }
        Ok(())
    }

    pub(crate) fn triangular(self) -> Result<()> {
        let dtype = self.specs[self.step.inputs[0]].dtype;
        let value = self
            .b
            .triangular_solve(self.step, &self.args, self.shapes, dtype)?;
        self.finish(value, None)
    }

    pub(crate) fn scan(self) -> Result<()> {
        let i = self.step.inputs[0];
        let (first, second) =
            self.b
                .scan(self.step, self.args[0], &self.specs[i], &self.shapes[i])?;
        self.finish(first, second)
    }

    pub(crate) fn statistics(self) -> Result<()> {
        let i = self.step.inputs[0];
        let (first, second) = self.b.statistics(
            self.step,
            self.args[0],
            &self.specs[i],
            &self.shapes[i],
            self.types[self.step.results.start],
        )?;
        self.finish(first, second)
    }

    pub(crate) fn single(self) -> Result<()> {
        let value = self.b.lower(
            self.step,
            &self.args,
            self.shapes,
            self.types[self.step.results.start],
            self.specs,
        )?;
        self.finish(value, None)
    }

    fn finish(self, first: Value, second: Option<Value>) -> Result<()> {
        let Self {
            b,
            step,
            types,
            values,
            ..
        } = self;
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

        Ok(())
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
    status: Option<Value>,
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
    // StableHLO truncates narrowing integers. Rivet saturates, so clamp in
    // the source type before converting, including signed/unsigned changes.
    fn cast(&mut self, mut x: Value, src: DType, dst: DType, output: TypeHandle) -> Value {
        fn bounds(d: DType) -> Option<(i64, i64)> {
            Some(match d {
                DType::U8 => (0, u8::MAX as i64),
                DType::U32 => (0, u32::MAX as i64),
                DType::I16 => (i16::MIN as i64, i16::MAX as i64),
                DType::I32 => (i32::MIN as i64, i32::MAX as i64),
                DType::I64 => (i64::MIN, i64::MAX),
                _ => return None,
            })
        }
        if let (Some((lo, hi)), Some((min, max))) = (bounds(src), bounds(dst)) {
            let ty = x.get_type(self.ctx);
            if lo < min {
                let mask = u64::MAX >> (64 - src.size_in_bytes() * 8);
                let lower = self.splat(ty, min as u64 & mask);
                x = emit!(self, MaximumOp, x, lower, ty);
            }
            if hi > max {
                let upper = self.splat(ty, max as u64);
                x = emit!(self, MinimumOp, x, upper, ty);
            }
        }
        emit!(self, ConvertOp, x, output)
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
        use crate::OpId::*;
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
            Conv1d | ConvTranspose1d => {
                let OpParams::Conv1d { options } = &s.params else {
                    return Err(unsupported());
                };
                self.convolution(args, shape(1), out, d, options, s.op == ConvTranspose1d)?
            }
            Conv2d | ConvTranspose2d => {
                let OpParams::Conv2d { options } = &s.params else {
                    return Err(unsupported());
                };
                self.convolution(args, shape(1), out, d, options, s.op == ConvTranspose2d)?
            }
            Pad | PadConstant | PadWithSame => {
                self.padding_with_fill(x, input, d, ty, &s.params, args.get(1).copied())?
            }
            Fft | FftComplex | Ifft | Rfft | Irfft => {
                self.spectral(s.op, &s.params, x, input, out, d)?
            }
            Stft => self.stft(s, args, shapes, d, ty)?,
            NanToNum => self.nan_to_num(x, d, &s.params, &args[1..])?,
            RoundTo if !float => {
                let OpParams::Decimals(n) = s.params else {
                    return Err(unsupported());
                };
                self.integer_round(x, input, d, n)?
            }
            RoundTo if float => {
                let OpParams::Decimals(n) = s.params else {
                    return Err(unsupported());
                };
                self.round_to(x, input, d, n)?
            }
            NanSum | NanMax | NanMin | MaskedSum => self.filtered_reduce(s, args, specs, ty)?,
            MaskedMean | NanMean | Mean | MeanDims | MeanKeepdim | MeanAll if !float => {
                self.integer_mean(s, args, specs, ty)?
            }
            MaskedMean | NanMean => self.filtered_reduce(s, args, specs, ty)?,
            LayerNorm | RmsNorm if float => self.feature_norm(s, args, shapes, ty)?,
            VectorNorm | Normalize | CosineSimilarity if float => {
                self.vector_op(s, args, specs, shapes, ty)?
            }
            SliceScatter | SliceScatter0 => {
                let (axis, start) = match s.params {
                    OpParams::SliceScatter { dim, start } => {
                        (crate::tensor::resolve_axis(dim, rank)?, start)
                    }
                    OpParams::Index(i) => (0, i),
                    _ => return Err(unsupported()),
                };
                let scalar = tensor(self.ctx, &[], ElementType::I64);
                let zero = self.splat(scalar, 0);
                let mut starts = vec![zero; rank];
                starts[axis] = self.splat(scalar, start as u64);
                emit!(self, DynamicUpdateSliceOp, x, args[1], starts, ty)
            }
            Diag | Diagonal | Trace => self.diagonal(s, x, spec, ty)?,
            CartesianGrid => {
                let xy = matches!(s.params, OpParams::GridIndexing(crate::GridIndexing::XY))
                    && args.len() > 1;
                let mut dims = out.clone();
                dims[args.len()] = 1;
                let item = tensor(self.ctx, &dims, element(d));
                let parts = args
                    .iter()
                    .enumerate()
                    .map(|(i, &arg)| {
                        let axis = if xy && i < 2 { 1 - i } else { i };
                        emit!(self, BroadcastInDimOp, arg, item, vec![axis])
                    })
                    .collect();
                emit!(self, ConcatenateOp, parts, ty, args.len())
            }
            Cross => {
                let OpParams::Dim(dim) = s.params else {
                    return Err(unsupported());
                };
                let axis = crate::tensor::resolve_axis(dim, out.len())?;
                let a = self.broadcast(x, input, out, d)?;
                let b = self.broadcast(args[1], shape(1), out, d)?;
                let mut rotate = |v, start| {
                    let tail = self.range(v, out, axis, start, 3, d);
                    let head = self.range(v, out, axis, 0, start, d);
                    emit!(self, ConcatenateOp, vec![tail, head], ty, axis)
                };
                let (a1, a2, b1, b2) = (rotate(a, 1), rotate(a, 2), rotate(b, 1), rotate(b, 2));
                let p = emit!(self, MultiplyOp, a1, b2, ty);
                let q = emit!(self, MultiplyOp, a2, b1, ty);
                emit!(self, SubtractOp, p, q, ty)
            }
            MaxPool2d | AvgPool2d => self.pool(x, &s.params, d, out, ty)?,
            Cholesky => {
                let factor = if input.contains(&0) {
                    x
                } else {
                    emit!(self, CholeskyOp, x, ty, true)
                };
                self.check_diagonal(
                    factor,
                    input,
                    d,
                    rivet_pjrt::RuntimeCheck::NotPositiveDefinite,
                )?;
                factor
            }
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
            Copy | Contiguous | ForceContiguous | ToDevice | CopyTo => x,
            Slice | Unfold => {
                let base = crate::Layout::contiguous(spec.dims());
                let (layout, reverse) = match &s.params {
                    OpParams::Slice(indices) => base.as_ref().slice_plan(indices)?,
                    OpParams::Unfold { dim, size, step } => (
                        base.as_ref().unfold(
                            crate::tensor::resolve_axis(*dim, rank)?,
                            *size,
                            *step,
                        )?,
                        vec![],
                    ),
                    _ => return Err(unsupported()),
                };
                let len = spec.shape.checked_elem_count()?;
                layout.as_ref().validate_for_storage(len)?;
                let v = self.view(x, len, layout.as_ref(), out, d)?;
                if reverse.is_empty() {
                    v
                } else {
                    emit!(self, ReverseOp, v, ty, reverse)
                }
            }
            Roll | RollDims => {
                let (shifts, dims): (&[i32], &[isize]) = match &s.params {
                    OpParams::Roll { shift, dim } => {
                        (std::slice::from_ref(shift), std::slice::from_ref(dim))
                    }
                    OpParams::RollDims { shifts, dims } => (shifts, dims),
                    _ => return Err(unsupported()),
                };
                if shifts.len() != dims.len() {
                    return Err(unsupported());
                }
                let mut v = x;
                for (&shift, &dim) in shifts.iter().zip(dims) {
                    let axis = crate::tensor::resolve_axis(dim, rank)?;
                    let n = input[axis];
                    if n == 0 {
                        continue;
                    }
                    let pivot = n - i64::from(shift).rem_euclid(n);
                    if pivot == n {
                        continue;
                    }
                    let tail = self.range(v, input, axis, pivot, n, d);
                    let head = self.range(v, input, axis, 0, pivot, d);
                    v = emit!(self, ConcatenateOp, vec![tail, head], ty, axis);
                }
                v
            }
            Repeat | RepeatDim | RepeatInterleave => {
                // Each repeated axis gets an adjacent broadcast dimension.
                // Interleaving puts it after the original dimension.
                if out.contains(&0) {
                    return Ok(self.splat(ty, 0));
                }
                let mut dims = vec![1; out.len() - rank];
                dims.extend_from_slice(input);
                let mut expanded = vec![];
                let mut map = vec![];
                for (i, (&len, &total)) in dims.iter().zip(out).enumerate() {
                    let copies = total / len;
                    let inner = s.op == RepeatInterleave;
                    if !inner && copies != 1 {
                        expanded.push(copies);
                    }
                    if i >= out.len() - rank {
                        map.push(expanded.len());
                    }
                    expanded.push(len);
                    if inner && copies != 1 {
                        expanded.push(copies);
                    }
                }
                let tmp = tensor(self.ctx, &expanded, element(d));
                let v = emit!(self, BroadcastInDimOp, x, tmp, map);
                emit!(self, ReshapeOp, v, ty)
            }
            Outer => {
                let a = emit!(self, BroadcastInDimOp, x, ty, vec![0]);
                let b = emit!(self, BroadcastInDimOp, args[1], ty, vec![1]);
                emit!(self, MultiplyOp, a, b, ty)
            }
            PowiScalar if args.len() == 2 => {
                // Preserve the scalar method's left-to-right multiplication
                // order and full unsigned exponent range for floating bases.
                let exponent = args[1];
                let et = exponent.get_type(self.ctx);
                let zero = self.splat(et, 0);
                let mut value = self.number(ty, d, 1.);
                for bit in (0..32).rev() {
                    let mask = self.splat(et, 1u64 << bit);
                    let set = emit!(self, AndOp, exponent, mask, et);
                    let active = self.cmp(set, zero, DType::U32, Dir::Ne)?;
                    let squared = emit!(self, MultiplyOp, value, value, ty);
                    let product = emit!(self, MultiplyOp, squared, x, ty);
                    value = emit!(self, SelectOp, active, product, squared, ty);
                }
                value
            }
            PowiScalar => {
                let OpParams::Power(n) = s.params else {
                    return Err(unsupported());
                };
                if n == 0 {
                    return Ok(self.number(ty, d, 1.));
                }
                let mut v = x;
                for bit in (0..n.ilog2()).rev() {
                    v = emit!(self, MultiplyOp, v, v, ty);
                    if n & (1 << bit) != 0 {
                        v = emit!(self, MultiplyOp, v, x, ty);
                    }
                }
                v
            }
            Cat | Stack => {
                let OpParams::Dim(axis) = s.params else {
                    return Err(unsupported());
                };
                let axis = crate::tensor::resolve_axis(axis, out.len())?;
                let mut inputs = args.to_vec();
                if s.op == Stack {
                    let mut shape = out.clone();
                    shape[axis] = 1;
                    let item = tensor(self.ctx, &shape, element(d));
                    for v in &mut inputs {
                        *v = emit!(self, ReshapeOp, *v, item);
                    }
                }
                emit!(self, ConcatenateOp, inputs, ty, axis)
            }
            Flip => {
                let OpParams::Dims(ref dims) = s.params else {
                    return Err(unsupported());
                };
                let axes = dims
                    .iter()
                    .map(|&a| crate::tensor::resolve_axis(a, rank))
                    .collect::<Result<Vec<_>>>()?;
                emit!(self, ReverseOp, x, ty, axes)
            }
            Get | GetOnDim => {
                let (axis, index) = match s.params {
                    OpParams::Index(i) => (0, i),
                    OpParams::GetOnDim { dim, index } => {
                        (crate::tensor::resolve_axis(dim, rank)?, index)
                    }
                    _ => return Err(unsupported()),
                };
                let mut shape = input.to_vec();
                shape[axis] = 1;
                let item = tensor(self.ctx, &shape, element(d));
                let mut lo = vec![0; rank];
                let mut hi = input.iter().map(|&n| n as u64).collect::<Vec<_>>();
                lo[axis] = index as u64;
                hi[axis] = index as u64 + 1;
                let v = emit!(self, SliceOp, x, item, lo, hi, vec![1; rank]);
                emit!(self, ReshapeOp, v, ty)
            }
            MoveDim | MoveDims => {
                let (src, dst): (&[isize], &[isize]) = match &s.params {
                    OpParams::MoveDim {
                        source,
                        destination,
                    } => (
                        std::slice::from_ref(source),
                        std::slice::from_ref(destination),
                    ),
                    OpParams::MoveDims {
                        source,
                        destination,
                    } => (source, destination),
                    _ => return Err(unsupported()),
                };
                let mut axes = vec![None; rank];
                let mut moved = vec![false; rank];
                for (&a, &b) in src.iter().zip(dst) {
                    let a = crate::tensor::resolve_axis(a, rank)?;
                    moved[a] = true;
                    axes[crate::tensor::resolve_axis(b, rank)?] = Some(a);
                }
                let mut remaining = (0..rank).filter(|&a| !moved[a]);
                let order = axes
                    .into_iter()
                    .map(|a| a.or_else(|| remaining.next()).ok_or_else(unsupported))
                    .collect::<Result<Vec<_>>>()?;
                emit!(self, TransposeOp, x, ty, order)
            }
            Clamp | ClampMin | ClampMax | RsubScalar | RdivScalar => {
                let scalar = |b: &mut Self, v: OpScalar| {
                    if v.dtype() == d {
                        Ok(b.splat(ty, scalar_bits(v)))
                    } else {
                        Err(unsupported())
                    }
                };
                match s.params {
                    OpParams::None if s.op == Clamp && args.len() == 3 => {
                        let lo = self.broadcast(args[1], &[], out, d)?;
                        let hi = self.broadcast(args[2], &[], out, d)?;
                        let v = self.extreme(x, lo, d, false)?;
                        self.extreme(v, hi, d, true)?
                    }
                    OpParams::Clamp { min, max } => {
                        let lo = scalar(self, min)?;
                        let hi = scalar(self, max)?;
                        let v = self.extreme(x, lo, d, false)?;
                        self.extreme(v, hi, d, true)?
                    }
                    OpParams::Scalar(v) => {
                        let y = scalar(self, v)?;
                        match s.op {
                            ClampMin => self.extreme(x, y, d, false)?,
                            ClampMax => self.extreme(x, y, d, true)?,
                            RsubScalar => emit!(self, SubtractOp, y, x, ty),
                            RdivScalar if float => emit!(self, DivideOp, y, x, ty),
                            RdivScalar => self.integer_div(s, y, x, d, out)?,
                            _ => return Err(unsupported()),
                        }
                    }
                    _ => return Err(unsupported()),
                }
            }
            Cast => self.cast(x, d, specs[s.results.start].dtype, ty),
            Flatten | FlattenAll | FlattenFrom | FlattenTo | View | ViewInfer | Reshape
            | ReshapeInfer | Squeeze | Unsqueeze | SqueezeAll | SqueezeDims | UnsqueezeDims => {
                emit!(self, ReshapeOp, x, ty)
            }
            BroadcastAs | BroadcastLeft => self.broadcast(x, input, out, d)?,
            Transpose | SwapDims | Permute | T => {
                let mut p: Vec<_> = (0..rank).collect();
                if s.op == T {
                    p.swap(rank - 2, rank - 1)
                } else if let OpParams::Dims(axes) = &s.params {
                    let axes = axes
                        .iter()
                        .map(|&a| crate::tensor::resolve_axis(a, rank))
                        .collect::<Result<Vec<_>>>()?;
                    if matches!(s.op, Transpose | SwapDims) {
                        p.swap(axes[0], axes[1])
                    } else {
                        p = axes
                    }
                } else {
                    return Err(unsupported());
                }
                emit!(self, TransposeOp, x, ty, p)
            }
            Matmul | BroadcastMatmul | Mv | Dot | Gram | Addmm | Addmv | Addr | Baddbmm
            | Addbmm | MatrixCopy | BatchMv | BatchAddmv | Tensordot | TensordotAxes => {
                self.product(s, args, shapes, d, ty)?
            }
            NormL1 => {
                let abs = emit!(self, AbsOp, x, x.get_type(self.ctx));
                self.reduce(abs, input, d, &(0..rank).collect::<Vec<_>>(), Sum)?
            }
            ZerosLike => self.splat(ty, 0),
            OnesLike => self.number(ty, d, 1.),
            FullLike if args.len() == 2 => self.broadcast(args[1], &[], out, d)?,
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
            Ceil | Floor | Round | Trunc if d.is_int() => x,
            Abs | Relu if matches!(d, DType::U8 | DType::U32) => x,
            Sign if d.is_int() => {
                let zero = self.splat(ty, 0);
                let nonzero = self.cmp(x, zero, d, Dir::Ne)?;
                let magnitude = emit!(self, ConvertOp, nonzero, ty);
                if matches!(d, DType::U8 | DType::U32) {
                    magnitude
                } else {
                    let negative = self.cmp(x, zero, d, Dir::Lt)?;
                    let minus_one = emit!(self, NegateOp, magnitude, ty);
                    emit!(self, SelectOp, negative, minus_one, magnitude, ty)
                }
            }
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
            Silu | Gelu if float => {
                let result = if s.op == Silu {
                    let y = emit!(self, LogisticOp, x, ty);
                    emit!(self, MultiplyOp, x, y, ty)
                } else {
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
                };
                // The limit at negative infinity is zero, not -inf * 0.
                let neg_inf = self.number(ty, d, f64::NEG_INFINITY);
                let at_limit = self.cmp(x, neg_inf, d, Dir::Eq)?;
                let zero = self.number(ty, d, -0.);
                emit!(self, SelectOp, at_limit, zero, result, ty)
            }
            Affine => {
                let (m, a) = match s.params {
                    OpParams::Affine { mul, add } => (
                        self.affine_constant(ty, d, mul),
                        self.affine_constant(ty, d, add),
                    ),
                    OpParams::None if args.len() == 3 => (
                        self.broadcast(args[1], &[], out, d)?,
                        self.broadcast(args[2], &[], out, d)?,
                    ),
                    _ => return Err(unsupported()),
                };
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
                    Div | DivScalar | BroadcastDiv => self.integer_div(s, x, y, d, out)?,
                    Minimum | MinimumScalar | BroadcastMinimum => self.extreme(x, y, d, true)?,
                    Maximum | MaximumScalar | BroadcastMaximum => self.extreme(x, y, d, false)?,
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
            LogicalNot | LogicalAnd | LogicalOr | LogicalXor if d == DType::U8 => {
                let a = self.mask(x, input, out)?;
                let pred = a.get_type(self.ctx);
                let v = if s.op == LogicalNot {
                    emit!(self, NotOp, a, pred)
                } else {
                    let b = self.mask(args[1], shape(1), out)?;
                    match s.op {
                        LogicalAnd => emit!(self, AndOp, a, b, pred),
                        LogicalOr => emit!(self, OrOp, a, b, pred),
                        _ => emit!(self, XorOp, a, b, pred),
                    }
                };
                emit!(self, ConvertOp, v, ty)
            }
            Any | All | AnyDim | AllDim if d == DType::U8 => {
                let plan = crate::tensor::ops::infer::reduction_plan(
                    s.op,
                    spec.dims(),
                    &s.params.infer_options(),
                )?;
                let kind = if matches!(s.op, Any | AnyDim) {
                    Max
                } else {
                    Min
                };
                let v = self.reduce(x, input, d, &plan.axes, kind)?;
                let zero = self.splat(v.get_type(self.ctx), 0);
                let is_true = self.cmp(v, zero, d, Dir::Ne)?;
                let v = emit!(self, ConvertOp, is_true, v.get_type(self.ctx));
                emit!(self, ReshapeOp, v, ty)
            }
            IsClose => {
                let a = self.broadcast(x, input, out, d)?;
                let b = self.broadcast(args[1], shape(1), out, d)?;
                let close = if float {
                    let a = self.wide(a, out);
                    let b = self.wide(b, out);
                    self.close_mask(a, b, &s.params, &args[2..])?
                } else {
                    self.integer_close(a, b, out, &s.params, &args[2..])?
                };
                emit!(self, ConvertOp, close, ty)
            }
            IsNan | IsInf | IsFinite | ToMask => {
                let t = x.get_type(self.ctx);
                let v = match s.op {
                    ToMask => self.nonzero_mask(x, input, d)?,
                    _ if !float => return Ok(self.splat(ty, u64::from(s.op == IsFinite))),
                    IsNan => self.cmp(x, x, d, Dir::Ne)?,
                    _ => {
                        let abs = emit!(self, AbsOp, x, t);
                        let inf = self.number(t, d, f64::INFINITY);
                        self.cmp(abs, inf, d, if s.op == IsInf { Dir::Eq } else { Dir::Lt })?
                    }
                };
                emit!(self, ConvertOp, v, ty)
            }
            MaskFill => {
                let mask = self.mask(args[1], shape(1), out)?;
                let fill = match s.params {
                    OpParams::Scalar(v) if v.dtype() == d => self.splat(ty, scalar_bits(v)),
                    OpParams::None if args.len() == 3 => self.broadcast(args[2], &[], out, d)?,
                    _ => return Err(unsupported()),
                };
                let v = self.broadcast(x, input, out, d)?;
                emit!(self, SelectOp, mask, fill, v, ty)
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
                if s.op == Powi {
                    self.powi(lhs, rhs, d, specs[s.inputs[1]].dtype, out)?
                } else if !float
                    && matches!(
                        s.op,
                        Fmod | FmodScalar
                            | Remainder
                            | RemainderScalar
                            | FloorDivide
                            | FloorDivideScalar
                    )
                {
                    self.integer_div(s, lhs, rhs, d, out)?
                } else {
                    self.binary(s.op, lhs, rhs, d, ty)?
                }
            }
            BitwiseNot if d.is_int() => emit!(self, NotOp, x, ty),
            Round | Trunc | Sign | Elu | LeakyRelu | Softplus | Asin | Acos | Atan | Sinh
            | Cosh | Asinh | Acosh | Atanh | Deg2Rad | Rad2Deg | Erf | GeluErf
                if float =>
            {
                self.math(s, x, d, ty, args.get(1).copied())?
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
        self.reducer_body(block, scalar, d, kind)?;
        Ok(self.push(op))
    }
    fn reducer_body(
        &mut self,
        block: Ptr<BasicBlock>,
        scalar: TypeHandle,
        d: DType,
        kind: OpId,
    ) -> Result<()> {
        let a = block.deref(self.ctx).get_argument(0);
        let b = block.deref(self.ctx).get_argument(1);
        let mut inner = Lower {
            status: None,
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
        Ok(())
    }
}

mod view;
pub(crate) use crate::ir::hlo::view::view_module;

mod control;
pub(crate) mod index_order;
mod integer;
mod linalg;
mod linear_spatial;
mod loops;
mod mask_counts;
mod math;
mod normalization;
mod power;
mod random_sequence;
mod reduction;
mod spatial;
mod spectral;

mod products;
