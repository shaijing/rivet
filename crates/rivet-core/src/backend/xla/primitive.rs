//! Single-primitive PJRT execution with layout-specialized CPU inputs.

use std::sync::LazyLock;

use rivet_pjrt::{PjrtExecutable, RuntimeCheck};

use crate::DType::*;
use crate::backend::xla::{cache::Cache, client};
use crate::tensor::ops::{Eager, infer::check_dtype};
use crate::{DType, Device, Error, OpId, OpParams, Result, Tensor, TensorSpec};

#[cfg(test)]
fn shared_compiled_dtypes(id: OpId) -> &'static [DType] {
    id.primitive().lowering.map_or(&[], |reg| reg.shared_dtypes)
}

pub(crate) fn compiles(id: OpId, location: Device) -> bool {
    let def = id.primitive();
    def.lowering
        .is_some_and(|reg| reg.compiles(location, def.kind))
}

pub(crate) fn supported_dtypes(id: OpId, location: Device) -> &'static [DType] {
    let def = id.primitive();
    if location.is_host() {
        return def.host_dtypes;
    }
    if let Some(types) = def.eager_dtypes {
        return types.for_device(location);
    }
    match def.lowering {
        Some(rule) if rule.compiles(location, def.kind) => {
            if location.is_cpu() {
                rule.cpu_dtypes
            } else {
                rule.shared_dtypes
            }
        }
        _ => &[],
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Key {
    views: super::InputViews,
    id: OpId,
    inputs: Vec<TensorSpec>,
    params: Params,
    dynamic: Option<Vec<TensorSpec>>,
}

// Preserve signed zero, NaN payloads and full-width integers in cache keys.
#[derive(Clone, PartialEq, Eq)]
enum Params {
    Structured(&'static str, Vec<u64>),
    None,

    Axis(isize, bool),
    Axes(Vec<isize>, bool),
    Pad(isize, usize, usize),
    Triangular(crate::TriangularOptions),
    Stats(Vec<isize>, bool, usize),
}

impl Params {
    fn axes(dims: &[isize], keepdim: bool) -> Self {
        match dims {
            [axis] => Self::Axis(*axis, keepdim),
            _ => Self::Axes(dims.to_vec(), keepdim),
        }
    }

    fn key(p: &OpParams) -> Result<Self> {
        Ok(match p {
            OpParams::None => Self::None,

            OpParams::Triangular { options } => Self::Triangular(*options),
            OpParams::Stats {
                dims,
                keepdim,
                correction,
            } => Self::Stats(dims.clone(), *keepdim, *correction),
            OpParams::Offset(axis) | OpParams::Dim(axis) => Self::Axis(*axis, false),
            OpParams::PadAxis { dim, left, right } => Self::Pad(*dim, *left, *right),
            OpParams::Dims(dims) => Self::axes(dims, false),
            OpParams::DimsKeep { dims, keepdim } => Self::axes(dims, *keepdim),
            _ => {
                // Use the exact typed fields without formatting a custom-call string.
                let mut words = Vec::new();
                Self::Structured(crate::ir::write_fields(p, &mut words)?, words)
            }
        })
    }
}

static PROGRAMS: LazyLock<Cache<Key, PjrtExecutable>> = LazyLock::new(Cache::new);

/// Process-wide statistics for single-primitive PJRT executables.
pub fn primitive_cache_info() -> super::cache::CacheInfo {
    PROGRAMS.info()
}

/// Drop cached single-primitive executables and reset their statistics.
/// In-flight executions retain their executable handles.
pub fn clear_primitive_cache() {
    PROGRAMS.clear();
}

// The IR registration already describes how to encode each typed signature.
// Only compiled primitives pay for encoding, lowering and buffer conversion.
pub(crate) trait CompileRule<Op: Eager<I, P>, I, P> {
    fn compile_and_run(location: Device, op: Op, inputs: I, params: P) -> Result<Op::Output>;
}

impl<Op: Eager<I, P>, I, P> CompileRule<Op, I, P> for crate::ir::rules::Composite {
    fn compile_and_run(_: Device, op: Op, inputs: I, p: P) -> Result<Op::Output> {
        op.eager(inputs, p)
    }
}

impl<Op: Eager<I, P>, I, P> CompileRule<Op, I, P> for crate::ir::rules::Unsupported {
    fn compile_and_run(_: Device, op: Op, _: I, _: P) -> Result<Op::Output> {
        Err(Error::UnsupportedBackendOperation { op: op.id().name() })
    }
}

impl<Op, P, C, I: crate::ir::rules::Operands> CompileRule<Op, I, P> for crate::ir::rules::Direct<C>
where
    Op: Eager<I, P>,
    Op::Output: crate::DiffValue,
    C: crate::ir::rules::Encode<P>,
{
    fn compile_and_run(location: Device, op: Op, inputs: I, params: P) -> Result<Op::Output> {
        use crate::DiffValue;
        Op::Output::from_tensors(inputs.with_args(C::encode(params)?, |xs, p| {
            execute(location, op.id(), xs, p)
        })?)
    }
}

fn execute(location: Device, id: OpId, xs: &[&Tensor], params: OpParams) -> Result<Vec<Tensor>> {
    let x = xs[0];
    if xs.iter().any(|t| t.device() != x.device()) {
        return Err(Error::DeviceMismatch);
    }
    if matches!(id, OpId::Any | OpId::All | OpId::AnyDim | OpId::AllDim) && x.dtype() != U8 {
        return Err(Error::UnexpectedDType {
            expected: U8,
            actual: x.dtype(),
        });
    }
    check_dtype(id, x.dtype(), supported_dtypes(id, location))?;
    if x.device().is_host_accessible()
        && let Some(values) = super::preflight::check(id, xs, &params)?
    {
        return Ok(values);
    }
    if let OpParams::Scalar(s) = params
        && !matches!(id, OpId::Powf | OpId::Elu | OpId::LeakyRelu)
        && s.dtype() != x.dtype()
    {
        return Err(Error::DTypeMismatch {
            lhs: x.dtype(),
            rhs: s.dtype(),
        });
    }
    use crate::{OpScalar, ParamRule};
    let rule = id.primitive().param_rule;
    if rule == ParamRule::Static {
        return submit(location, id, xs, params, 0);
    }
    let typed = |s: OpScalar| {
        if s.dtype() != x.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: x.dtype(),
                rhs: s.dtype(),
            });
        }
        s.to_tensor(&location)
    };
    let coeff = |v| OpScalar::coefficient(v, x.dtype()).to_tensor(&location);
    if rule == ParamRule::Mixed {
        // Keep only the structural fields and scalar dtypes in the key.
        // The original typed descriptor still supplies output inference.
        let mut options = params;
        let lift = |s: &mut OpScalar| {
            let slot = OpScalar::coefficient(0., s.dtype());
            std::mem::replace(s, slot).to_tensor(&location)
        };
        let mut operands = xs.to_vec();
        let fill;
        let off;
        let neg;
        match &mut options {
            OpParams::Close { rtol, atol, .. } => {
                if !rtol.is_finite() || !atol.is_finite() || *rtol < 0. || *atol < 0. {
                    return Err(Error::InvalidTolerance);
                }
                fill = OpScalar::F64(std::mem::take(rtol)).to_tensor(&location)?;
                off = OpScalar::F64(std::mem::take(atol)).to_tensor(&location)?;
                operands.extend([&fill, &off]);
            }
            OpParams::NanToNum {
                nan,
                posinf,
                neginf,
            } => {
                fill = coeff(std::mem::take(nan))?;
                operands.push(&fill);
                if let Some(v) = posinf {
                    off = coeff(std::mem::take(v))?;
                    operands.push(&off);
                }
                if let Some(v) = neginf {
                    neg = coeff(std::mem::take(v))?;
                    operands.push(&neg);
                }
            }
            OpParams::OneHotFill {
                on_value,
                off_value,
                ..
            } => {
                fill = lift(on_value)?;
                off = lift(off_value)?;
                operands.extend([&fill, &off]);
            }
            OpParams::SliceFill { value, .. }
            | OpParams::PadConstant { value, .. }
            | OpParams::StackPadded { fill: value, .. }
            | OpParams::PadSequence { fill: value, .. } => {
                fill = lift(value)?;
                operands.push(&fill);
            }
            _ => return Err(Error::Ir("invalid mixed parameter registration".into())),
        }
        return submit(location, id, &operands, options, operands.len() - xs.len());
    }
    match (params, xs) {
        (OpParams::Power(n), [a]) => submit(
            location,
            id,
            &[a, &OpScalar::U32(n).to_tensor(&location)?],
            OpParams::None,
            1,
        ),
        (OpParams::Scalar(s), [a]) => {
            if !location.is_cpu()
                && matches!(
                    id,
                    OpId::BitwiseLeftShiftScalar | OpId::BitwiseRightShiftScalar
                )
            {
                super::preflight::check(id, xs, &OpParams::Scalar(s))?;
            }
            let scalar = match s {
                OpScalar::F64(v) if id == OpId::Powf => coeff(v)?,
                // Test for zero before narrowing an activation coefficient.
                OpScalar::F64(_) if matches!(id, OpId::Elu | OpId::LeakyRelu) => {
                    s.to_tensor(&location)?
                }
                _ => typed(s)?,
            };
            match rule {
                ParamRule::Right(pair) => submit(location, pair, &[a, &scalar], OpParams::None, 0),
                ParamRule::Left(pair) => submit(location, pair, &[&scalar, a], OpParams::None, 0),
                _ => submit(location, id, &[a, &scalar], OpParams::None, 1),
            }
        }
        (OpParams::Scalar(s), [a, b]) => {
            submit(location, id, &[a, b, &typed(s)?], OpParams::None, 1)
        }
        (OpParams::Clamp { min, max }, [a]) => submit(
            location,
            id,
            &[a, &typed(min)?, &typed(max)?],
            OpParams::None,
            2,
        ),
        (OpParams::Affine { mul, add }, [a]) => submit(
            location,
            id,
            &[a, &coeff(mul)?, &coeff(add)?],
            OpParams::None,
            2,
        ),
        _ => Err(Error::Ir("invalid dynamic parameter registration".into())),
    }
}

// Scalar operands are real PJRT inputs. Neither their value nor their
// original scalar spelling participates in the specialization key.
fn submit(
    location: Device,
    id: OpId,
    xs: &[&Tensor],
    params: OpParams,
    lifted: usize,
) -> Result<Vec<Tensor>> {
    let x = xs[0];
    let dynamic = crate::ir::dynamic_outputs(id, xs, &params)?;
    let physical = if location.is_cpu() {
        super::InputViews::collect(xs.iter().copied())?
    } else {
        None
    };
    let exact = super::InputViews::default();
    let views = physical.as_ref().map_or(&exact, |(views, _)| views);
    let options = Params::key(&params)?;
    let specs = || xs.iter().map(|x| x.spec());
    let program = PROGRAMS.get_by_reason(
        |key| {
            key.id == id
                && &key.views == views
                && key.params == options
                && key.dynamic == dynamic
                && key.inputs.len() == xs.len()
                && specs().eq(&key.inputs)
        },
        || Key {
            views: views.clone(),
            id,
            inputs: specs().cloned().collect(),
            params: options.clone(),
            dynamic: dynamic.clone(),
        },
        |previous| match previous {
            None => "empty primitive cache",
            Some(k) if k.id != id => "new primitive",
            Some(k) if k.params != options => "static primitive parameters changed",
            Some(k) if k.dynamic != dynamic => "dynamic output signature changed",
            Some(k) if k.views != *views => "physical input layout changed",
            _ => "input shape, dtype or device changed",
        },
        || -> Result<_> {
            let inputs = specs().cloned().collect::<Vec<_>>();
            let plan = crate::ir::primitive_with_operands(
                id,
                &inputs,
                params.clone(),
                dynamic.clone(),
                lifted,
            )?;
            let text =
                plan.stablehlo_with_views(crate::LoweringContext::for_location(location)?, views)?;
            client(location)?
                .compile_generated(
                    &text,
                    plan.outputs()
                        .map(|s| s.shape.elem_count().saturating_mul(s.dtype.size_in_bytes())),
                )
                .map_err(Error::Pjrt)
        },
    )?;
    let results = if let Some((_, buffers)) = physical {
        program.run_refs(buffers.iter().map(|b| b.as_ref()))
    } else {
        // Keep common arities on the stack, including mixed exact/view inputs.
        let buffers: &[_] = match xs {
            [a] => &[a.pjrt_input()?],
            [a, b] => &[a.pjrt_input()?, b.pjrt_input()?],
            [a, b, c] => &[a.pjrt_input()?, b.pjrt_input()?, c.pjrt_input()?],
            _ => &xs
                .iter()
                .map(|x| x.pjrt_input())
                .collect::<Result<Vec<_>>>()?,
        };
        program.run_refs(buffers.iter().map(|b| b.as_ref()))
    }
    .map_err(|e| {
        if let rivet_pjrt::Error::Check(check) = e {
            let dtype = x.dtype();
            match check {
                RuntimeCheck::DivisionByZero => Error::DivisionByZero { dtype },
                RuntimeCheck::RoundingOverflow => Error::RoundingOverflow { dtype },
                RuntimeCheck::InvalidIndex => {
                    crate::ir::hlo::index_order::diagnose(id, xs, &params).unwrap_or(Error::Pjrt(e))
                }
                RuntimeCheck::InvalidClass => {
                    super::diagnostic::class_error(x, &params).unwrap_or(Error::Pjrt(e))
                }
                RuntimeCheck::InvalidScale
                | RuntimeCheck::InvalidZeroPoint
                | RuntimeCheck::NonfiniteQuantization
                | RuntimeCheck::InvalidWeight
                | RuntimeCheck::InsufficientWeight
                | RuntimeCheck::NegativeLength
                | RuntimeCheck::ExcessLength
                | RuntimeCheck::InvalidBins
                | RuntimeCheck::InvalidEdges
                | RuntimeCheck::LoopLimit
                | RuntimeCheck::DynamicShape => Error::InvalidArgument {
                    op: id.name(),
                    reason: check.message(),
                },
                RuntimeCheck::SingularPivot
                | RuntimeCheck::ZeroDiagonal
                | RuntimeCheck::NotPositiveDefinite => {
                    super::diagnostic::matrix_error(id, xs).unwrap_or(Error::Pjrt(e))
                }
                RuntimeCheck::NegativeExponent | RuntimeCheck::ExponentOutOfRange => {
                    // Preserve the offending value for eager diagnostics. The
                    // success path only transfers the shared scalar status.
                    let value = xs[1]
                        .cpu()
                        .and_then(|v| v.to_dtype(I64))
                        .and_then(|v| v.to_vec::<i64>())
                        .ok()
                        .and_then(|values| {
                            values.into_iter().find(|&v| {
                                if dtype.is_int() {
                                    v < 0
                                } else {
                                    i32::try_from(v).is_err()
                                }
                            })
                        });
                    let Some(value) = value else {
                        return Error::Pjrt(e);
                    };
                    Error::InvalidIntegerOperand {
                        op: id.name(),
                        value,
                        reason: if dtype.is_int() {
                            "integer bases require nonnegative exponents"
                        } else {
                            "floating bases require a signed 32-bit exponent"
                        },
                    }
                }
            }
        } else if x.device().is_host_accessible() {
            super::diagnostic::restore(e, id, x.dtype())
        } else {
            Error::Pjrt(e)
        }
    })?;
    // Input validation inside FFI can fail asynchronously. Surface the
    // producer error at the operation boundary for host-accessible tensors.
    if x.device().is_host_accessible()
        && id
            .primitive()
            .lowering_plan(
                crate::LoweringContext::for_location(location)?,
                x.dtype(),
                true,
            )
            .is_some_and(|plan| plan.ffi_target().is_some())
    {
        for b in &results {
            b.block_until_ready()
                .map_err(|e| super::diagnostic::restore(e, id, x.dtype()))?;
        }
    }
    results.into_iter().map(Tensor::from_pjrt_buffer).collect()
}

#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod tests {
    use crate::backend::xla::primitive::*;
    use crate::{Device, IrKind, OpScalar};

    #[test]
    fn parameter_keys_preserve_axes_and_float_bits() -> Result<()> {
        let axis = Params::key(&OpParams::Dim(-1))?;
        assert!(axis == Params::key(&OpParams::Dims(vec![-1]))?);
        assert!(
            axis != Params::key(&OpParams::DimsKeep {
                dims: vec![-1],
                keepdim: true
            })?
        );
        assert!(axis != Params::key(&OpParams::Dim(0))?);
        let close = |rtol| {
            Params::key(&OpParams::Close {
                rtol,
                atol: 0.,
                equal_nan: false,
            })
        };
        assert!(close(-0.)? != close(0.)?);
        let nan = f64::from_bits(0x7ff8_0000_0000_0001);
        assert!(close(nan)? == close(nan)?);
        assert!(close(nan)? != close(f64::from_bits(nan.to_bits() + 1))?);
        Ok(())
    }

    #[test]
    fn shared_compiled_primitives_on_available_devices() -> Result<()> {
        check_device(Device::Cpu)?;
        if rivet_pjrt::PjrtClient::cuda_device_count().map_err(Error::Pjrt)? > 0 {
            check_device(Device::Cuda(0))?;
        }
        Ok(())
    }

    fn check_device(device: Device) -> Result<()> {
        use crate::OpId::*;
        // This fixture supplies the homogeneous 2x2 signatures of the
        // shared CPU/CUDA set. Structured CPU calls have per-op fixtures in
        // rivet-xla/tests/cpu_ops.rs and tests/test_xla_cpu_ops.py.
        for &id in OpId::all()
            .iter()
            .filter(|&&id| !shared_compiled_dtypes(id).is_empty() && compiles(id, device))
        {
            if fixtures::verify(id, device)
                .map_err(|e| Error::Ir(format!("structured {id}: {e}")))?
            {
                continue;
            }
            let op = id.primitive();
            assert_eq!(op.ir_kind, IrKind::Direct, "{id}");
            let integer = !shared_compiled_dtypes(id).contains(&F32) && id != WhereCond;
            let params = match id {
                BatchMv | Gram => OpParams::Transpose(false),
                Trace => OpParams::Diagonal {
                    offset: 0,
                    dim1: 0,
                    dim2: 1,
                },
                SliceScatter => OpParams::SliceScatter { dim: 0, start: 0 },
                SliceScatter0 => OpParams::Index(0),
                TriangularSolve
                | TriangularSolveWithOptions
                | BatchTriangularSolve
                | BatchTriangularSolveVector => OpParams::Triangular {
                    options: Default::default(),
                },
                Cat | Stack => OpParams::Dim(1),
                NanMean => OpParams::DimKeep {
                    dim: 1,
                    keepdim: false,
                },
                MaskedMean => OpParams::MaskedReduction {
                    dims: Some(vec![1]),
                    keepdim: false,
                },
                RoundTo => OpParams::Decimals(1),
                IsClose => OpParams::Close {
                    rtol: 1e-5,
                    atol: 1e-8,
                    equal_nan: false,
                },
                Tril | Triu => OpParams::Offset(0),
                PadWithZeros => OpParams::PadAxis {
                    dim: 1,
                    left: 1,
                    right: 2,
                },
                Norm => OpParams::None,
                LogSumExp | LogSumExpKeepdim => OpParams::Dims(vec![1]),
                VarWithCorrection | StdWithCorrection => OpParams::Correction {
                    dim: 1,
                    correction: 1,
                },
                VarDims | VarMeanDims | StdDims | StdMeanDims => OpParams::Stats {
                    dims: vec![1],
                    keepdim: false,
                    correction: 1,
                },
                Var | VarMean | Std | StdMean | VarKeepdim | StdKeepdim | MaskedSoftmax
                | ArgMin | ArgMax | ArgMinKeepdim | ArgMaxKeepdim | Cumsum | Cumprod | Cummin
                | Cummax => OpParams::Dim(1),
                BitwiseAndScalar
                | BitwiseOrScalar
                | BitwiseXorScalar
                | BitwiseLeftShiftScalar
                | BitwiseRightShiftScalar => OpParams::Scalar(OpScalar::I32(1)),

                Sum | Prod | Min | Max | Mean | SumKeepdim | ProdKeepdim | MinKeepdim
                | MaxKeepdim | MeanKeepdim | Softmax | LogSoftmax => OpParams::Dim(1),
                SumDims | MeanDims | ProdDims | MaxDims | MinDims | LogSumExpDims => {
                    OpParams::DimsKeep {
                        dims: vec![1],
                        keepdim: false,
                    }
                }
                AddScalar | SubScalar | MulScalar | DivScalar | RdivScalar | MinimumScalar
                | MaximumScalar | Atan2Scalar | EqScalar | NeScalar | LtScalar | LeScalar
                | GtScalar | GeScalar | RemainderScalar | FmodScalar | FloorDivideScalar
                | HypotScalar => OpParams::Scalar(OpScalar::F32(2.)),
                Elu | LeakyRelu | Powf => OpParams::Scalar(OpScalar::F64(2.)),
                Affine => OpParams::Affine { mul: 2., add: 1. },
                _ => OpParams::None,
            };
            let run = |target: &Device| -> Result<Vec<Tensor>> {
                let xs = (0..op.schema.inputs.bounds().0)
                    .map(|i| {
                        let dims = if matches!(id, Dot | Outer)
                            || (matches!(id, Mv | BatchMv | BatchTriangularSolveVector) && i == 1)
                        {
                            vec![2]
                        } else {
                            vec![2, 2]
                        };
                        if id == LogicalAnd
                            || (id == WhereCond && i == 0)
                            || (matches!(id, MaskedSoftmax | MaskedMean) && i == 1)
                        {
                            return Tensor::from_slice(&[0u8, 1, 2, 0], dims, target);
                        }
                        if integer || (id == Powi && i == 1) {
                            return Tensor::from_slice(&[1i32, 2, 3, 4], dims, target);
                        }
                        let data = if id == Cholesky {
                            [4., 1., 1., 3.]
                        } else if id == Acosh {
                            [1.25f32, 1.5, 1.75, 2.]
                        } else {
                            [0.25f32, 0.5, 0.75, 0.875]
                        };
                        let len = dims.iter().product::<usize>();
                        Tensor::from_slice(&data[..len], dims, target)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let replay = op.ir.expect("direct IR rule").replay;
                replay(&xs.iter().collect::<Vec<_>>(), &params)
            };
            let expected =
                fixtures::reference(id).map_err(|e| Error::Ir(format!("cpu {id}: {e}")))?;

            let actual = run(&device).map_err(|e| Error::Ir(format!("PJRT {id}: {e}")))?;
            assert_eq!(actual.len(), expected.len(), "{id}");
            // Eigenvectors and singular vectors are unique up to sign for
            // this nondegenerate 2x2 fixture. QR admits the same ambiguity.
            // Use one sign per column and apply it to the paired row too.
            let mut signs = [1.0f32; 2];
            for (part, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
                assert_eq!(actual.device(), &device);
                let actual = actual.cpu()?;
                assert_eq!(actual.spec(), expected.spec(), "{id}");
                if actual.dtype().is_int() {
                    assert_eq!(
                        actual.to_dtype(I64)?.to_vec::<i64>()?,
                        expected.to_dtype(I64)?.to_vec::<i64>()?,
                        "{id}"
                    );
                } else {
                    let mut values = actual.to_vec::<f32>()?;
                    let reference = expected.to_vec::<f32>()?;
                    if matches!((id, part), (Eigh, 1) | (Svd | Qr, 0)) {
                        for (j, sign) in signs.iter_mut().enumerate() {
                            let dot = values[j] * reference[j] + values[2 + j] * reference[2 + j];
                            *sign = dot.signum();
                            values[j] *= *sign;
                            values[2 + j] *= *sign;
                        }
                    } else if matches!((id, part), (Svd, 2) | (Qr, 1)) {
                        for (row, sign) in values.chunks_exact_mut(2).zip(signs) {
                            for x in row {
                                *x *= sign;
                            }
                        }
                    }
                    for (a, b) in values.into_iter().zip(reference) {
                        assert!((a - b).abs() < 1e-5, "{id}: {a} vs {b}");
                    }
                }
            }
        }
        Ok(())
    }
}
