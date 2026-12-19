//! Single-primitive PJRT execution. Specialize on logical inputs, never on
//! buffer identities or views. Packing a view has its own compilation cache.
use super::{cache::Cache, client};
use crate::tensor::ops::{Eager, infer::check_dtype};
use crate::{DType, Device, Error, OpId, OpKind, OpParams, Result, Tensor, TensorSpec};
use rivet_pjrt::PjrtExecutable;
use std::sync::LazyLock;

use DType::*;
const FLOAT: &[DType] = &[BF16, F16, F32, F64];
const ALL: &[DType] = &[U8, U32, I16, I32, I64, BF16, F16, F32, F64];

// Only advertise supported lowerings. An IR declaration alone
// does not guarantee StableHLO support for the operation or element type.
fn shared_compiled_dtypes(id: OpId) -> &'static [DType] {
    use OpId::*;
    match id {
        Cat | Stack | IsFinite | IsInf | IsNan | Abs | Tril | Triu | PadWithZeros | Add
        | AddScalar | BroadcastAdd | Sub | SubScalar | BroadcastSub | Mul | MulScalar
        | BroadcastMul | Square | Minimum | MinimumScalar | BroadcastMinimum | Maximum
        | MaximumScalar | BroadcastMaximum | Sum | SumDims | SumKeepdim | SumAll | Prod
        | ProdDims | ProdKeepdim | ProdAll | Max | MaxAll | MaxDims | MaxKeepdim | Min | MinAll
        | MinDims | MinKeepdim | Eq | Ne | Lt | Le | Gt | Ge | EqScalar | NeScalar | LtScalar
        | LeScalar | GtScalar | GeScalar | Cumsum | Cumprod | Cummin | Cummax | ArgMin | ArgMax
        | ArgMinKeepdim | ArgMaxKeepdim => ALL,
        Cholesky
        | Lu
        | Qr
        | Svd
        | Eigh
        | TriangularSolve
        | TriangularSolveWithOptions
        | BatchTriangularSolve
        | BatchTriangularSolveVector => &[F32, F64],
        WhereCond => &[U8],
        BitwiseNot
        | BitwiseAnd
        | BitwiseOr
        | BitwiseXor
        | BitwiseLeftShift
        | BitwiseRightShift
        | BitwiseAndScalar
        | BitwiseOrScalar
        | BitwiseXorScalar
        | BitwiseLeftShiftScalar
        | BitwiseRightShiftScalar => &[U8, U32, I16, I32, I64],
        Neg => &[I16, I32, I64, BF16, F16, F32, F64],
        Matmul | BroadcastMatmul | Dot | Mv | Sin | Cos | Tan | Tanh | Sigmoid | Exp | Log
        | Log1p | Expm1 | Sqrt | Rsqrt | Ceil | Floor | Relu | Recip | Silu | Gelu | Affine
        | Div | DivScalar | BroadcastDiv | Pow | Powf | BroadcastPow | Atan2 | Atan2Scalar
        | Softmax | LogSoftmax | Mean | MeanDims | MeanKeepdim | MeanAll | Round | Trunc | Sign
        | Elu | LeakyRelu | Softplus | Asin | Acos | Atan | Sinh | Cosh | Asinh | Acosh | Atanh
        | Deg2Rad | Rad2Deg | Erf | GeluErf | Hypot | HypotScalar | LogSumExp | LogSumExpDims
        | LogSumExpKeepdim | Norm | Var | Std | VarMean | StdMean | VarDims | VarKeepdim
        | VarMeanDims | StdDims | StdKeepdim | StdMeanDims | MaskedSoftmax | Remainder
        | RemainderScalar | Fmod | FmodScalar | FloorDivide | FloorDivideScalar | Powi => FLOAT,
        _ => &[],
    }
}

pub(crate) fn compiles(id: OpId, location: Device) -> bool {
    if matches!(location, Device::Cuda(_)) && !cfg!(feature = "cuda-13") {
        return false;
    }
    !shared_compiled_dtypes(id).is_empty()
        || (location == Device::Cpu
            && id.primitive().lowering.is_some_and(|r| r.cpu_extension)
            && !matches!(id.primitive().kind, OpKind::View | OpKind::Transfer)
            && id != OpId::Slice)
}

pub(crate) fn supported_dtypes(id: OpId, location: Device) -> &'static [DType] {
    use OpId::*;
    match id {
        Arange | ArangeStep | Zeros | Ones | Full | ZerosLike | OnesLike | FullLike | Slice
        | Flatten | FlattenAll | FlattenFrom | FlattenTo | Reshape | ReshapeInfer => ALL,
        _ if matches!(id.primitive().kind, OpKind::View | OpKind::Transfer) => ALL,
        Rand | Randn | RandLike | RandnLike | RandInt | RandPerm | Multinomial | Categorical => {
            crate::host_kernels::supported_dtypes(id)
        }
        _ if location == Device::Cpu
            && (id.primitive().kind == OpKind::InPlace
                || id.primitive().lowering.is_some_and(|r| r.cpu_extension)
                || matches!(
                    id,
                    Eye | Linspace
                        | Logspace
                        | TrilMask
                        | TriuMask
                        | ContainsNan
                        | AllClose
                        | ArgMaxAbs
                )) =>
        {
            crate::host_kernels::supported_dtypes(id)
        }
        _ if compiles(id, location) => shared_compiled_dtypes(id),
        _ => &[],
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Key {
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
    Scalar(DType, u64),
    Affine(u64, u64),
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
            OpParams::Scalar(s) => Self::Scalar(s.dtype(), crate::ir::scalar_bits(*s)),
            OpParams::Affine { mul, add } => Self::Affine(mul.to_bits(), add.to_bits()),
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
    if x.device().is_host_accessible() {
        if let Some(values) = super::preflight::check(id, xs, &params)? {
            return Ok(values);
        }
    }
    let dynamic = crate::ir::dynamic_outputs(id, xs, &params)?;
    if let OpParams::Scalar(s) = params
        && !matches!(id, OpId::Powf | OpId::Elu | OpId::LeakyRelu)
        && s.dtype() != x.dtype()
    {
        return Err(Error::DTypeMismatch {
            lhs: x.dtype(),
            rhs: s.dtype(),
        });
    }
    // Keep the lookup borrowed. Neither tensor handles nor their views
    // belong in the cache. Only a miss needs owned input specs.
    let options = Params::key(&params)?;
    let specs = || xs.iter().map(|x| x.spec());
    let program = PROGRAMS.get_by(
        |key| {
            key.id == id
                && key.params == options
                && key.dynamic == dynamic
                && key.inputs.len() == xs.len()
                && specs().eq(&key.inputs)
        },
        || Key {
            id,
            inputs: specs().cloned().collect(),
            params: options.clone(),
            dynamic: dynamic.clone(),
        },
        || -> Result<_> {
            let inputs = specs().cloned().collect::<Vec<_>>();
            let plan = crate::ir::primitive_program(id, &inputs, params, dynamic.clone())?;
            let text = plan.lower_module(
                crate::LoweringContext::for_location(location),
                x.device().is_host_accessible(),
            )?;
            client(location)?
                .compile_generated(
                    &text,
                    plan.outputs()
                        .map(|s| s.shape.elem_count().saturating_mul(s.dtype.size_in_bytes())),
                )
                .map_err(Error::Pjrt)
        },
    )?;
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
    let results = program
        .run_refs(buffers.iter().map(|b| b.as_ref()))
        .map_err(|e| {
            if x.device().is_host_accessible() {
                super::diagnostic::restore(e, id, x.dtype())
            } else {
                Error::Pjrt(e)
            }
        })?;
    // Input validation inside FFI can fail asynchronously. Surface the
    // producer error at the operation boundary for host-accessible tensors.
    if x.device().is_host_accessible()
        && (id.primitive().uses_host_ffi(x.dtype(), false)
            || matches!(
                id,
                OpId::Powi
                    | OpId::Cholesky
                    | OpId::TriangularSolve
                    | OpId::TriangularSolveWithOptions
                    | OpId::BatchTriangularSolve
                    | OpId::BatchTriangularSolveVector
            ))
    {
        for b in &results {
            b.block_until_ready()
                .map_err(|e| super::diagnostic::restore(e, id, x.dtype()))?;
        }
    }
    results.into_iter().map(Tensor::from_pjrt_buffer).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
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
        use OpId::*;
        // This fixture supplies the homogeneous 2x2 signatures of the
        // shared CPU/CUDA set. Structured CPU calls have per-op fixtures in
        // rivet-xla/tests/cpu_ops.rs and tests/test_xla_cpu_ops.py.
        for &id in OpId::all()
            .iter()
            .filter(|&&id| !shared_compiled_dtypes(id).is_empty() && compiles(id, device))
        {
            let op = id.primitive();
            assert_eq!(op.ir_kind, IrKind::Direct, "{id}");
            let integer = !shared_compiled_dtypes(id).contains(&F32) && id != WhereCond;
            let params = match id {
                TriangularSolve
                | TriangularSolveWithOptions
                | BatchTriangularSolve
                | BatchTriangularSolveVector => OpParams::Triangular {
                    options: Default::default(),
                },
                Cat | Stack => OpParams::Dim(1),
                Tril | Triu => OpParams::Offset(0),
                PadWithZeros => OpParams::PadAxis {
                    dim: 1,
                    left: 1,
                    right: 2,
                },
                Norm => OpParams::None,
                LogSumExp | LogSumExpKeepdim => OpParams::Dims(vec![1]),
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
                AddScalar | SubScalar | MulScalar | DivScalar | MinimumScalar | MaximumScalar
                | Atan2Scalar | EqScalar | NeScalar | LtScalar | LeScalar | GtScalar | GeScalar
                | RemainderScalar | FmodScalar | FloorDivideScalar | HypotScalar => {
                    OpParams::Scalar(OpScalar::F32(2.))
                }
                Elu | LeakyRelu | Powf => OpParams::Scalar(OpScalar::F64(2.)),
                Affine => OpParams::Affine { mul: 2., add: 1. },
                _ => OpParams::None,
            };
            let run = |target: &Device| -> Result<Vec<Tensor>> {
                let xs = (0..op.schema.inputs.bounds().0)
                    .map(|i| {
                        let dims = if id == Dot
                            || (matches!(id, Mv | BatchTriangularSolveVector) && i == 1)
                        {
                            vec![2]
                        } else {
                            vec![2, 2]
                        };
                        if (id == WhereCond && i == 0) || (id == MaskedSoftmax && i == 1) {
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
            let expected = super::super::host_ffi::host_reference(|| run(&Device::Cpu))
                .map_err(|e| Error::Ir(format!("cpu {id}: {e}")))?;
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
