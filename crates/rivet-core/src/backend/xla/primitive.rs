//! Single-primitive PJRT execution. Specialize on logical inputs, never on
//! buffer identities or views. Packing a view has its own compilation cache.
use super::{cache::Cache, client};
use crate::tensor::ops::{Eager, infer::check_dtype};
use crate::{DType, DeviceLocation, Error, OpId, OpKind, OpParams, Result, Tensor, TensorSpec};
use rivet_pjrt::PjrtExecutable;
use std::sync::LazyLock;

use DType::*;
const FLOAT: &[DType] = &[BF16, F16, F32, F64];
const ALL: &[DType] = &[U8, U32, I16, I32, I64, BF16, F16, F32, F64];

// Only advertise verified single-result lowerings. An IR declaration alone
// does not guarantee StableHLO support for the operation or element type.
fn compiled_dtypes(id: OpId) -> &'static [DType] {
    use OpId::*;
    match id {
        Add | AddScalar | BroadcastAdd | Sub | SubScalar | BroadcastSub | Mul | MulScalar
        | BroadcastMul | Square | Minimum | MinimumScalar | BroadcastMinimum | Maximum
        | MaximumScalar | BroadcastMaximum => ALL,
        Neg | Abs => &[I16, I32, I64, BF16, F16, F32, F64],
        Matmul | BroadcastMatmul | Dot | Mv | Sin | Cos | Tan | Tanh | Sigmoid | Exp | Log
        | Log1p | Expm1 | Sqrt | Rsqrt | Ceil | Floor | Relu | Recip | Silu | Gelu | Affine
        | Div | DivScalar | BroadcastDiv | Pow | Powf | BroadcastPow | Atan2 | Atan2Scalar
        | Softmax | LogSoftmax | Sum | SumDims | SumKeepdim | SumAll | Prod | ProdDims
        | ProdKeepdim | ProdAll | Mean | MeanDims | MeanKeepdim | MeanAll | Max | MaxAll
        | MaxDims | MaxKeepdim | Min | MinAll | MinDims | MinKeepdim => FLOAT,
        _ => &[],
    }
}

pub(crate) fn compiles(id: OpId) -> bool {
    !compiled_dtypes(id).is_empty()
}

pub(crate) fn supported_dtypes(id: OpId) -> &'static [DType] {
    use OpId::*;
    match id {
        Arange | ArangeStep | Zeros | Ones | Full | ZerosLike | OnesLike | FullLike | Slice
        | Flatten | FlattenAll | FlattenFrom | FlattenTo | Reshape | ReshapeInfer => ALL,
        _ if matches!(id.primitive().kind, OpKind::View | OpKind::Transfer) => ALL,
        _ => compiled_dtypes(id),
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Key {
    id: OpId,
    inputs: Vec<TensorSpec>,
    params: Params,
}

// Preserve signed zero, NaN payloads and full-width integers in cache keys.
#[derive(Clone, PartialEq, Eq)]
enum Params {
    None,
    Scalar(DType, u64),
    Affine(u64, u64),
    Axes(Vec<isize>, bool),
}

impl Params {
    fn key(p: &OpParams) -> Result<Self> {
        Ok(match p {
            OpParams::None => Self::None,
            OpParams::Scalar(s) => Self::Scalar(s.dtype(), crate::ir::scalar_bits(*s)),
            OpParams::Affine { mul, add } => Self::Affine(mul.to_bits(), add.to_bits()),
            OpParams::Dim(axis) => Self::Axes(vec![*axis], false),
            OpParams::Dims(dims) => Self::Axes(dims.clone(), false),
            OpParams::DimsKeep { dims, keepdim } => Self::Axes(dims.clone(), *keepdim),
            _ => return Err(Error::Ir("unsupported XLA primitive parameters".into())),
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
    fn compile_and_run(
        location: DeviceLocation,
        op: Op,
        inputs: I,
        params: P,
    ) -> Result<Op::Output>;
}

impl<Op: Eager<I, P>, I, P> CompileRule<Op, I, P> for crate::ir::rules::Unsupported {
    fn compile_and_run(_: DeviceLocation, op: Op, _: I, _: P) -> Result<Op::Output> {
        Err(Error::UnsupportedBackendOperation { op: op.id().name() })
    }
}

impl<'a, Op, P, C, const N: usize> CompileRule<Op, [&'a Tensor; N], P>
    for crate::ir::rules::Direct<C>
where
    Op: Eager<[&'a Tensor; N], P>,
    Op::Output: crate::DiffValue,
    C: crate::ir::rules::Encode<P>,
{
    fn compile_and_run(
        location: DeviceLocation,
        op: Op,
        inputs: [&'a Tensor; N],
        params: P,
    ) -> Result<Op::Output> {
        use crate::DiffValue;
        Op::Output::from_tensors(execute(location, op.id(), &inputs, C::encode(params)?)?)
    }
}

fn execute(
    location: DeviceLocation,
    id: OpId,
    xs: &[&Tensor],
    params: OpParams,
) -> Result<Vec<Tensor>> {
    let x = xs[0];
    if xs.iter().any(|t| t.device() != x.device()) {
        return Err(Error::DeviceMismatch);
    }
    check_dtype(id, x.dtype(), compiled_dtypes(id))?;
    if let OpParams::Scalar(s) = params
        && !matches!(id, OpId::Powf)
        && s.dtype() != x.dtype()
    {
        return Err(Error::DTypeMismatch {
            lhs: x.dtype(),
            rhs: s.dtype(),
        });
    }
    let key = Key {
        id,
        inputs: xs.iter().map(|x| x.spec().clone()).collect(),
        params: Params::key(&params)?,
    };
    let program = PROGRAMS.get(&key, || -> Result<_> {
        let text = crate::ir::primitive_hlo(id, &key.inputs, params)?;
        client(location)?
            .compile_stablehlo(&text)
            .map_err(Error::Pjrt)
    })?;
    let buffers = xs
        .iter()
        .map(|x| x.to_pjrt_buffer())
        .collect::<Result<Vec<_>>>()?;
    program
        .run_buffers(&buffers)
        .map_err(Error::Pjrt)?
        .into_iter()
        .map(Tensor::from_pjrt_buffer)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, IrKind, OpScalar};

    #[test]
    fn compiled_primitives_match_native_execution() -> Result<()> {
        check_device(Device::xla_cpu())?;
        if rivet_pjrt::PjrtClient::cuda_device_count().map_err(Error::Pjrt)? > 0 {
            check_device(Device::xla_cuda(0))?;
        }
        Ok(())
    }

    fn check_device(device: Device) -> Result<()> {
        use OpId::*;
        for &id in OpId::all().iter().filter(|&&id| compiles(id)) {
            let op = id.primitive();
            assert_eq!(op.ir_kind, IrKind::Direct, "{id}");
            let params = match id {
                Sum | Prod | Min | Max | Mean | SumKeepdim | ProdKeepdim | MinKeepdim
                | MaxKeepdim | MeanKeepdim | Softmax | LogSoftmax => OpParams::Dim(1),
                SumDims | MeanDims | ProdDims | MaxDims | MinDims => OpParams::DimsKeep {
                    dims: vec![1],
                    keepdim: false,
                },
                AddScalar | SubScalar | MulScalar | DivScalar | MinimumScalar | MaximumScalar
                | Atan2Scalar => OpParams::Scalar(OpScalar::F32(2.)),
                Powf => OpParams::Scalar(OpScalar::F64(2.)),
                Affine => OpParams::Affine { mul: 2., add: 1. },
                _ => OpParams::None,
            };
            let run = |target: &Device| -> Result<Tensor> {
                let xs = (0..op.schema.inputs.bounds().0)
                    .map(|i| {
                        let dims = if id == Dot || (id == Mv && i == 1) {
                            vec![2]
                        } else {
                            vec![2, 2]
                        };
                        let data = [0.25f32, 0.5, 0.75, 1.0];
                        let len = dims.iter().product::<usize>();
                        Tensor::from_slice(&data[..len], dims, target)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let replay = op.ir.expect("direct IR rule").replay;
                let mut ys = replay(&xs.iter().collect::<Vec<_>>(), &params)?;
                assert_eq!(ys.len(), 1, "{id}");
                Ok(ys.remove(0))
            };
            let expected = run(&Device::Cpu).map_err(|e| Error::Ir(format!("native {id}: {e}")))?;
            let actual = run(&device).map_err(|e| Error::Ir(format!("PJRT {id}: {e}")))?;
            assert_eq!(actual.device(), &device);
            let actual = actual.cpu()?;
            assert_eq!(actual.spec(), expected.spec(), "{id}");
            for (a, b) in actual
                .to_vec::<f32>()?
                .into_iter()
                .zip(expected.to_vec::<f32>()?)
            {
                assert!((a - b).abs() < 1e-5, "{id}: {a} vs {b}");
            }
        }
        Ok(())
    }
}
