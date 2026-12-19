//! Rivet's logical tensor dialect. Device placement belongs to the signature.

use pliron::{attribute::AttributeDict, builtin::attributes::StringAttr, ident};
use pliron::{
    builtin::{
        op_interfaces::{IsTerminatorInterface, NOpdsInterface, NResultsInterface},
        types::{BF16Type, FP16Type, FP32Type, FP64Type, IntegerType, Signedness::*},
    },
    context::Context,
    derive::{pliron_attr, pliron_op, pliron_type},
    r#type::TypeHandle,
};

use crate::ir::dialect::options::TriangleFlags;
use crate::ir::invalid;
use crate::{DType, TensorSpec};
use crate::{OpParams, OpScalar, Result};

pub(super) mod options;
#[pliron_type(
    name = "rivet.tensor",
    format = "`<` $element ` [` vec($dims, CharSpace(`,`)) ` ]>`",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct TensorType {
    element: TypeHandle,
    dims: Vec<usize>,
}

pub(super) fn tensor_type(ctx: &Context, spec: &TensorSpec) -> TypeHandle {
    let element = match spec.dtype {
        DType::U8 => IntegerType::get(ctx, 8, Unsigned).into(),
        DType::U32 => IntegerType::get(ctx, 32, Unsigned).into(),
        DType::I16 => IntegerType::get(ctx, 16, Signed).into(),
        DType::I32 => IntegerType::get(ctx, 32, Signed).into(),
        DType::I64 => IntegerType::get(ctx, 64, Signed).into(),
        DType::BF16 => BF16Type::get(ctx).into(),
        DType::F16 => FP16Type::get(ctx).into(),
        DType::F32 => FP32Type::get(ctx).into(),
        DType::F64 => FP64Type::get(ctx).into(),
    };
    TensorType::get(ctx, element, spec.dims().to_vec()).into()
}

#[pliron_op(name="rivet.return",format,interfaces=[IsTerminatorInterface,NResultsInterface<0>],verifier="succ")]
pub(super) struct Return;
#[pliron_op(name="rivet.capture",format,interfaces=[NOpdsInterface<0>,NResultsInterface<1>],verifier="succ")]
pub(super) struct Capture;
#[pliron_op(name = "rivet.while_loop", format, verifier = "succ")]
pub(super) struct While;
#[pliron_op(name = "rivet.scan", format, verifier = "succ")]
pub(super) struct Scan;
#[pliron_op(name = "rivet.cond", format, verifier = "succ")]
pub(super) struct Cond;
#[pliron_attr(name = "rivet.slot", format = "$0", verifier = "succ")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Slot(pub usize);

#[pliron_attr(name = "rivet.count", format = "$0", verifier = "succ")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Count(pub usize);

#[pliron_attr(
    name = "rivet.axes",
    format = "`[` vec($dims, CharSpace(`,`)) `]` `:` $keep",
    verifier = "succ"
)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Axes {
    pub dims: Vec<i64>,
    pub keep: bool,
}

#[pliron_attr(
    name = "rivet.shape",
    format = "`[` vec($0, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct ShapeAttr(pub Vec<i64>);

#[pliron_attr(
    name = "rivet.bits",
    format = "`[` vec($0, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Bits(pub Vec<u64>);

pub(crate) fn scalar_bits(s: OpScalar) -> u64 {
    match s {
        OpScalar::U8(v) => v.into(),
        OpScalar::U32(v) => v.into(),
        OpScalar::I16(v) => v as u16 as u64,
        OpScalar::I32(v) => v as u32 as u64,
        OpScalar::I64(v) => v as u64,
        OpScalar::BF16(v) => v.to_bits().into(),
        OpScalar::F16(v) => v.to_bits().into(),
        OpScalar::F32(v) => v.to_bits().into(),
        OpScalar::F64(v) => v.to_bits(),
    }
}
fn decode_scalar(t: DType, bits: u64) -> OpScalar {
    match t {
        DType::U8 => OpScalar::U8(bits as u8),
        DType::U32 => OpScalar::U32(bits as u32),
        DType::I16 => OpScalar::I16(bits as i16),
        DType::I32 => OpScalar::I32(bits as i32),
        DType::I64 => OpScalar::I64(bits as i64),
        DType::BF16 => OpScalar::BF16(half::bf16::from_bits(bits as u16)),
        DType::F16 => OpScalar::F16(half::f16::from_bits(bits as u16)),
        DType::F32 => OpScalar::F32(f32::from_bits(bits as u32)),
        DType::F64 => OpScalar::F64(f64::from_bits(bits)),
    }
}

pub(super) fn attributes(params: &OpParams) -> Result<AttributeDict> {
    let mut a = AttributeDict::default();
    let axes = |d: &[isize], keep| Axes {
        dims: d.iter().map(|&v| v as i64).collect(),
        keep,
    };
    match params {
        OpParams::Offset(v) => a.set(ident!("offset"), axes(&[*v], false)),
        OpParams::Narrow { dim, start, len } => {
            a.set(ident!("dim"), axes(&[*dim], false));
            a.set(ident!("start"), Count(*start));
            a.set(ident!("len"), Count(*len));
        }
        OpParams::PadAxis { dim, left, right } => {
            a.set(ident!("dim"), axes(&[*dim], false));
            a.set(ident!("left"), Count(*left));
            a.set(ident!("right"), Count(*right));
        }
        OpParams::Triangular { options } => {
            a.set(ident!("triangular"), Count(options.flags() as usize))
        }
        OpParams::None => (),
        OpParams::Dim(v) => a.set(ident!("dim"), axes(&[*v], false)),
        OpParams::Dims(d) => a.set(ident!("dims"), axes(d, false)),
        OpParams::Stats {
            dims,
            keepdim,
            correction,
        } => {
            a.set(ident!("reduce"), axes(dims, *keepdim));
            a.set(ident!("correction"), Count(*correction));
        }
        OpParams::DimsKeep { dims, keepdim } => a.set(ident!("reduce"), axes(dims, *keepdim)),
        OpParams::Shape(d) => a.set(
            ident!("shape"),
            ShapeAttr(
                d.iter()
                    .map(|&v| {
                        v.try_into()
                            .map_err(|_| invalid("IR dimension exceeds i64"))
                    })
                    .collect::<Result<_>>()?,
            ),
        ),
        OpParams::DType(t) => a.set(ident!("dtype"), StringAttr::from(t.name())),
        OpParams::Scalar(s) => {
            a.set(ident!("dtype"), StringAttr::from(s.dtype().name()));
            a.set(ident!("scalar"), Bits(vec![scalar_bits(*s)]));
        }
        OpParams::Affine { mul, add } => {
            a.set(ident!("affine"), Bits(vec![mul.to_bits(), add.to_bits()]))
        }
        _ => options::encode(&mut a, params)?,
    }
    Ok(a)
}

pub(super) fn decode(a: &AttributeDict) -> Result<OpParams> {
    if let Some(kind) = a.get::<StringAttr>(&ident!("params")) {
        return options::decode(a, kind.as_str());
    }
    let dims = |axes: &Axes| axes.dims.iter().map(|&n| n as isize).collect();
    Ok(if let Some(flags) = a.get::<Count>(&ident!("triangular")) {
        let options = u8::try_from(flags.0)
            .ok()
            .and_then(crate::TriangularOptions::from_flags)
            .ok_or_else(|| invalid("invalid triangular options"))?;
        OpParams::Triangular { options }
    } else if let Some(d) = a.get::<Axes>(&ident!("offset")) {
        let [v] = d.dims[..] else {
            return Err(invalid("expected offset"));
        };
        OpParams::Offset(v as isize)
    } else if let Some(d) = a.get::<Axes>(&ident!("dim")) {
        let [n] = d.dims[..] else {
            return Err(invalid("expected a single axis"));
        };
        let dim = n as isize;
        if let Some(start) = a.get::<Count>(&ident!("start")) {
            OpParams::Narrow {
                dim,
                start: start.0,
                len: a
                    .get::<Count>(&ident!("len"))
                    .ok_or_else(|| invalid("expected len"))?
                    .0,
            }
        } else if let Some(left) = a.get::<Count>(&ident!("left")) {
            OpParams::PadAxis {
                dim,
                left: left.0,
                right: a
                    .get::<Count>(&ident!("right"))
                    .ok_or_else(|| invalid("expected right"))?
                    .0,
            }
        } else {
            OpParams::Dim(dim)
        }
    } else if let Some(d) = a.get::<Axes>(&ident!("dims")) {
        OpParams::Dims(dims(d))
    } else if let Some(d) = a.get::<Axes>(&ident!("reduce")) {
        if let Some(count) = a.get::<Count>(&ident!("correction")) {
            OpParams::Stats {
                dims: dims(d),
                keepdim: d.keep,
                correction: count.0,
            }
        } else {
            OpParams::DimsKeep {
                dims: dims(d),
                keepdim: d.keep,
            }
        }
    } else if let Some(d) = a.get::<ShapeAttr>(&ident!("shape")) {
        OpParams::Shape(d.0.iter().map(|&n| i128::from(n)).collect())
    } else if let Some(d) = a.get::<StringAttr>(&ident!("dtype")) {
        let dtype = [
            DType::U8,
            DType::U32,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::BF16,
            DType::F16,
            DType::F32,
            DType::F64,
        ]
        .into_iter()
        .find(|t| t.name() == d.as_str())
        .ok_or_else(|| invalid("unknown dtype"))?;
        if let Some(b) = a.get::<Bits>(&ident!("scalar")) {
            let [v] = b.0[..] else {
                return Err(invalid("expected one scalar"));
            };
            OpParams::Scalar(decode_scalar(dtype, v))
        } else {
            OpParams::DType(dtype)
        }
    } else if let Some(b) = a.get::<Bits>(&ident!("affine")) {
        let [mul, add] = b.0[..] else {
            return Err(invalid("expected affine coefficients"));
        };
        OpParams::Affine {
            mul: f64::from_bits(mul),
            add: f64::from_bits(add),
        }
    } else {
        OpParams::None
    })
}
