use crate::{IrError, Result};
use pliron::{
    attribute::AttributeDict,
    builtin::{
        attributes::StringAttr,
        op_interfaces::{
            IsTerminatorInterface, NOpdsInterface, NResultsInterface, OneResultInterface,
            SameOperandsAndResultType, SameOperandsType, SameResultsType,
        },
    },
    context::{Context, Ptr},
    derive::{pliron_attr, pliron_op, pliron_type},
    ident,
    op::Op as PlironOp,
    operation::Operation,
    r#type::TypeHandle,
    value::Value,
};

#[pliron_type(
    name = "rivet.tensor",
    format = "`<` $element ` [` vec($dims, CharSpace(`,`)) ` ]>`",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ArrayType {
    pub(crate) element: TypeHandle,
    pub(crate) dims: Vec<usize>,
}

#[pliron_attr(
    name = "rivet.bits",
    format = "`[` vec($0, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Clone, PartialEq, Debug, Hash)]
struct Bits(Vec<u64>);

#[pliron_attr(name = "rivet.source", format = "$0", verifier = "succ")]
#[derive(Clone, PartialEq, Debug, Hash)]
pub(crate) struct SourceIndex(pub(crate) usize);

#[pliron_attr(
    name = "rivet.axes",
    format = "`[` vec($dims, CharSpace(`,`)) `]` `:` $keep",
    verifier = "succ"
)]
#[derive(Clone, PartialEq, Debug, Hash)]
pub(crate) struct Axes {
    pub(crate) dims: Vec<usize>,
    pub(crate) keep: bool,
}

macro_rules! tensor_op {
    ($operation:ident, $name:literal, $arity:literal $(, $interface:ident)*) => {
        #[pliron_op(name = $name, format, interfaces = [NOpdsInterface<$arity>, OneResultInterface $(, $interface)*], verifier = "succ")]
        struct $operation;
    };
}

// An opaque runtime binding uses the source index to address the trace's
// side table. No device or closure handles enter the IR context.
#[pliron_op(name = "rivet.bound", format, verifier = "succ")]
struct BoundOp;

tensor_op!(ConstantOp, "rivet.constant", 0);
tensor_op!(ScalarOp, "rivet.scalar", 0);
tensor_op!(AddOp, "rivet.add", 2);
tensor_op!(MulOp, "rivet.mul", 2);
tensor_op!(
    SinOp,
    "rivet.sin",
    1,
    SameOperandsType,
    SameResultsType,
    SameOperandsAndResultType
);
tensor_op!(
    CosOp,
    "rivet.cos",
    1,
    SameOperandsType,
    SameResultsType,
    SameOperandsAndResultType
);
tensor_op!(SubOp, "rivet.sub", 2);
tensor_op!(DivOp, "rivet.div", 2);
tensor_op!(PowOp, "rivet.pow", 2);
tensor_op!(Atan2Op, "rivet.atan2", 2);
tensor_op!(HypotOp, "rivet.hypot", 2);
tensor_op!(NegOp, "rivet.neg", 1);
tensor_op!(ExpOp, "rivet.exp", 1);
tensor_op!(LogOp, "rivet.log", 1);
tensor_op!(TanhOp, "rivet.tanh", 1);
tensor_op!(SqrtOp, "rivet.sqrt", 1);
tensor_op!(SigmoidOp, "rivet.sigmoid", 1);
tensor_op!(LessOp, "rivet.lt", 2);
tensor_op!(LoopGuardOp, "rivet.loop_guard", 2);
tensor_op!(LoopIndexOp, "rivet.loop_index", 1);
tensor_op!(StopGradientOp, "rivet.stop_gradient", 1);
tensor_op!(IndexOp, "rivet.index", 1);
tensor_op!(IndexedAddOp, "rivet.indexed_add", 2);
tensor_op!(SpecialOp, "rivet.special", 1);
tensor_op!(PowfOp, "rivet.powf", 1);
tensor_op!(MeanOp, "rivet.mean", 1);
tensor_op!(PermuteOp, "rivet.permute", 1);
tensor_op!(CastOp, "rivet.cast", 1);
tensor_op!(RandomOp, "rivet.random", 0);
tensor_op!(SumOp, "rivet.sum", 1);
tensor_op!(ReshapeOp, "rivet.reshape", 1);
tensor_op!(BroadcastOp, "rivet.broadcast", 1);
tensor_op!(MatmulOp, "rivet.matmul", 2);

#[pliron_op(
    name = "rivet.return",
    format,
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
    verifier = "succ"
)]
pub(crate) struct ReturnOp;
#[pliron_op(name="rivet.yield",format,interfaces=[IsTerminatorInterface,NResultsInterface<0>],verifier="succ")]
pub(crate) struct YieldOp;

#[pliron_attr(
    name = "rivet.dims",
    format = "`[` vec($0, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(Clone, PartialEq, Debug, Hash)]
struct Dims(Vec<usize>);

#[pliron_attr(name = "rivet.index_map", format, verifier = "succ")]
#[derive(Clone, PartialEq, Eq, Debug, Hash)]
pub struct IndexMap {
    pub axis: usize,
    pub select: bool,
    pub transpose: bool,
    pub placement: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IndexData {
    pub map: IndexMap,
    pub full: Vec<usize>,
    pub indices: Vec<usize>,
    pub dtype: String,
    pub bits: Vec<u64>,
}

/// A tensor operation's static payload. Shapes of cast, reshape and broadcast
/// are carried by the SSA result type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    Region(crate::RegionKind, Vec<crate::ExecutionPlan>),
    Bound,
    Constant(Vec<u64>),
    Scalar(u64),
    Add,
    Mul,
    Sin,
    Cos,
    Sub,
    Div,
    Pow,
    Atan2,
    Hypot,
    Neg,
    Exp,
    Log,
    Tanh,
    Sqrt,
    Sigmoid,
    Less,
    LoopGuard,
    LoopIndex,
    StopGradient,
    Index(IndexData),
    IndexedAdd(IndexData),
    Special {
        name: String,
        parameters: Vec<u64>,
    },
    Powf(u64),
    Mean(Vec<usize>, bool),
    Permute(Vec<usize>),
    Cast,
    Random {
        distribution: String,
        key: u64,
        batch_rank: usize,
    },
    Sum(Vec<usize>, bool),
    Reshape,
    Broadcast,
    Matmul,
}

impl Op {
    pub(crate) fn project(&self, index: usize) -> Self {
        if index == 1
            && let Self::Region(crate::RegionKind::Scan(m), bodies) = self
        {
            return Self::Region(
                crate::RegionKind::Scan(crate::LoopInfo {
                    history: true,
                    ..*m
                }),
                bodies.clone(),
            );
        }
        self.clone()
    }
    pub(crate) fn build_many(
        self,
        ctx: &mut Context,
        source: usize,
        operands: Vec<Value>,
        types: Vec<TypeHandle>,
    ) -> Result<Ptr<Operation>> {
        let (info, arity) = match self {
            Self::Region(kind, bodies) => {
                return kind.build(ctx, source, operands, types, bodies);
            }
            Self::Bound => (BoundOp::get_concrete_op_info(), operands.len()),
            Self::Constant(..) => (ConstantOp::get_concrete_op_info(), 0),
            Self::Scalar(..) => (ScalarOp::get_concrete_op_info(), 0),
            Self::Add => (AddOp::get_concrete_op_info(), 2),
            Self::Mul => (MulOp::get_concrete_op_info(), 2),
            Self::Sin => (SinOp::get_concrete_op_info(), 1),
            Self::Cos => (CosOp::get_concrete_op_info(), 1),
            Self::Sub => (SubOp::get_concrete_op_info(), 2),
            Self::Div => (DivOp::get_concrete_op_info(), 2),
            Self::Pow => (PowOp::get_concrete_op_info(), 2),
            Self::Atan2 => (Atan2Op::get_concrete_op_info(), 2),
            Self::Hypot => (HypotOp::get_concrete_op_info(), 2),
            Self::Neg => (NegOp::get_concrete_op_info(), 1),
            Self::Exp => (ExpOp::get_concrete_op_info(), 1),
            Self::Log => (LogOp::get_concrete_op_info(), 1),
            Self::Tanh => (TanhOp::get_concrete_op_info(), 1),
            Self::Sqrt => (SqrtOp::get_concrete_op_info(), 1),
            Self::Sigmoid => (SigmoidOp::get_concrete_op_info(), 1),
            Self::Less => (LessOp::get_concrete_op_info(), 2),
            Self::LoopGuard => (LoopGuardOp::get_concrete_op_info(), 2),
            Self::LoopIndex => (LoopIndexOp::get_concrete_op_info(), 1),
            Self::StopGradient => (StopGradientOp::get_concrete_op_info(), 1),
            Self::Index(..) => (IndexOp::get_concrete_op_info(), 1),
            Self::IndexedAdd(..) => (IndexedAddOp::get_concrete_op_info(), 2),
            Self::Special { .. } => (SpecialOp::get_concrete_op_info(), 1),
            Self::Powf(..) => (PowfOp::get_concrete_op_info(), 1),
            Self::Mean(..) => (MeanOp::get_concrete_op_info(), 1),
            Self::Permute(..) => (PermuteOp::get_concrete_op_info(), 1),
            Self::Cast => (CastOp::get_concrete_op_info(), 1),
            Self::Random { .. } => (RandomOp::get_concrete_op_info(), 0),
            Self::Sum(..) => (SumOp::get_concrete_op_info(), 1),
            Self::Reshape => (ReshapeOp::get_concrete_op_info(), 1),
            Self::Broadcast => (BroadcastOp::get_concrete_op_info(), 1),
            Self::Matmul => (MatmulOp::get_concrete_op_info(), 2),
        };
        if types.is_empty() || (types.len() != 1 && !matches!(self, Self::Bound)) {
            return Err(IrError(format!(
                "instruction {source}: invalid result count"
            )));
        }
        if operands.len() != arity {
            return Err(IrError(format!(
                "instruction {source}: expected {arity} operands"
            )));
        }
        let ptr = Operation::new(ctx, info, types, operands, vec![], 0);
        let mut op = ptr.deref_mut(ctx);
        let attrs = &mut op.attributes;
        attrs.set(ident!("source"), SourceIndex(source));
        self.write_attributes(attrs);
        Ok(ptr)
    }

    pub(crate) fn write_attributes(self, attrs: &mut AttributeDict) {
        match self {
            Self::Constant(bits) => attrs.set(ident!("bits"), Bits(bits)),
            Self::Scalar(bits) | Self::Powf(bits) => attrs.set(ident!("bits"), Bits(vec![bits])),
            Self::Sum(dims, keep) | Self::Mean(dims, keep) => {
                attrs.set(ident!("axes"), Axes { dims, keep })
            }
            Self::Permute(dims) => attrs.set(ident!("axes"), Axes { dims, keep: false }),
            Self::Special { name, parameters } => {
                attrs.set(ident!("function"), StringAttr::from(name));
                attrs.set(ident!("bits"), Bits(parameters));
            }
            Self::Random {
                distribution,
                key,
                batch_rank,
            } => {
                attrs.set(ident!("function"), StringAttr::from(distribution));
                attrs.set(ident!("bits"), Bits(vec![key, batch_rank as u64]));
            }
            Self::Index(data) | Self::IndexedAdd(data) => {
                attrs.set(ident!("map"), data.map);
                attrs.set(ident!("full"), Dims(data.full));
                attrs.set(ident!("indices"), Dims(data.indices));
                attrs.set(ident!("dtype"), StringAttr::from(data.dtype));
                attrs.set(ident!("bits"), Bits(data.bits));
            }
            _ => {}
        }
    }

    pub(crate) fn can_merge(ptr: Ptr<Operation>, ctx: &Context) -> bool {
        Operation::get_op::<AddOp>(ptr, ctx).is_some()
            || Operation::get_op::<MulOp>(ptr, ctx).is_some()
            || Operation::get_op::<SinOp>(ptr, ctx).is_some()
            || Operation::get_op::<CosOp>(ptr, ctx).is_some()
    }

    pub(crate) fn decode(ctx: &Context, ptr: Ptr<Operation>) -> Result<Self> {
        if let Some(region) = crate::regions::decode(ctx, ptr)? {
            return Ok(region);
        }
        if Operation::get_op::<BoundOp>(ptr, ctx).is_some() {
            if ptr.deref(ctx).get_num_results() == 0 {
                return Err(IrError("missing runtime binding result".into()));
            }
            return Ok(Self::Bound);
        }
        let operation = ptr.deref(ctx);
        let attrs = &operation.attributes;
        let bits = || {
            attrs
                .get::<Bits>(&ident!("bits"))
                .map(|v| v.0.as_slice())
                .ok_or_else(|| IrError("missing bits".into()))
        };
        let single = || match bits()? {
            &[bits] => Ok(bits),
            _ => Err(IrError("expected a single literal".into())),
        };
        let axes = || {
            attrs
                .get::<Axes>(&ident!("axes"))
                .ok_or_else(|| IrError("missing axes".into()))
        };
        let function = || {
            attrs
                .get::<StringAttr>(&ident!("function"))
                .cloned()
                .map(String::from)
                .ok_or_else(|| IrError("missing function name".into()))
        };
        if Operation::get_op::<RandomOp>(ptr, ctx).is_some() {
            let &[key, rank] = bits()? else {
                return Err(IrError("invalid random draw".into()));
            };
            let batch_rank =
                usize::try_from(rank).map_err(|_| IrError("invalid batch rank".into()))?;
            return Ok(Self::Random {
                distribution: function()?,
                key,
                batch_rank,
            });
        }
        if Operation::get_op::<SpecialOp>(ptr, ctx).is_some() {
            return Ok(Self::Special {
                name: function()?,
                parameters: bits()?.to_vec(),
            });
        }
        if Operation::get_op::<IndexOp>(ptr, ctx).is_some()
            || Operation::get_op::<IndexedAddOp>(ptr, ctx).is_some()
        {
            let data = IndexData::decode(attrs)?;
            return Ok(if Operation::get_op::<IndexOp>(ptr, ctx).is_some() {
                Self::Index(data)
            } else {
                Self::IndexedAdd(data)
            });
        }
        if Operation::get_op::<ConstantOp>(ptr, ctx).is_some() {
            return Ok(Self::Constant(bits()?.to_vec()));
        }
        if Operation::get_op::<ScalarOp>(ptr, ctx).is_some() {
            return Ok(Self::Scalar(single()?));
        }
        if Operation::get_op::<AddOp>(ptr, ctx).is_some() {
            return Ok(Self::Add);
        }
        if Operation::get_op::<MulOp>(ptr, ctx).is_some() {
            return Ok(Self::Mul);
        }
        if Operation::get_op::<SinOp>(ptr, ctx).is_some() {
            return Ok(Self::Sin);
        }
        if Operation::get_op::<CosOp>(ptr, ctx).is_some() {
            return Ok(Self::Cos);
        }
        if Operation::get_op::<SubOp>(ptr, ctx).is_some() {
            return Ok(Self::Sub);
        }
        if Operation::get_op::<DivOp>(ptr, ctx).is_some() {
            return Ok(Self::Div);
        }
        if Operation::get_op::<PowOp>(ptr, ctx).is_some() {
            return Ok(Self::Pow);
        }
        if Operation::get_op::<Atan2Op>(ptr, ctx).is_some() {
            return Ok(Self::Atan2);
        }
        if Operation::get_op::<HypotOp>(ptr, ctx).is_some() {
            return Ok(Self::Hypot);
        }
        if Operation::get_op::<NegOp>(ptr, ctx).is_some() {
            return Ok(Self::Neg);
        }
        if Operation::get_op::<ExpOp>(ptr, ctx).is_some() {
            return Ok(Self::Exp);
        }
        if Operation::get_op::<LogOp>(ptr, ctx).is_some() {
            return Ok(Self::Log);
        }
        if Operation::get_op::<TanhOp>(ptr, ctx).is_some() {
            return Ok(Self::Tanh);
        }
        if Operation::get_op::<SqrtOp>(ptr, ctx).is_some() {
            return Ok(Self::Sqrt);
        }
        if Operation::get_op::<SigmoidOp>(ptr, ctx).is_some() {
            return Ok(Self::Sigmoid);
        }
        if Operation::get_op::<LessOp>(ptr, ctx).is_some() {
            return Ok(Self::Less);
        }
        if Operation::get_op::<LoopGuardOp>(ptr, ctx).is_some() {
            return Ok(Self::LoopGuard);
        }
        if Operation::get_op::<LoopIndexOp>(ptr, ctx).is_some() {
            return Ok(Self::LoopIndex);
        }
        if Operation::get_op::<StopGradientOp>(ptr, ctx).is_some() {
            return Ok(Self::StopGradient);
        }
        if Operation::get_op::<PowfOp>(ptr, ctx).is_some() {
            return Ok(Self::Powf(single()?));
        }
        if Operation::get_op::<MeanOp>(ptr, ctx).is_some() {
            return Ok(Self::Mean(axes()?.dims.clone(), axes()?.keep));
        }
        if Operation::get_op::<PermuteOp>(ptr, ctx).is_some() {
            return Ok(Self::Permute(axes()?.dims.clone()));
        }
        if Operation::get_op::<CastOp>(ptr, ctx).is_some() {
            return Ok(Self::Cast);
        }
        if Operation::get_op::<SumOp>(ptr, ctx).is_some() {
            return Ok(Self::Sum(axes()?.dims.clone(), axes()?.keep));
        }
        if Operation::get_op::<ReshapeOp>(ptr, ctx).is_some() {
            return Ok(Self::Reshape);
        }
        if Operation::get_op::<BroadcastOp>(ptr, ctx).is_some() {
            return Ok(Self::Broadcast);
        }
        if Operation::get_op::<MatmulOp>(ptr, ctx).is_some() {
            return Ok(Self::Matmul);
        }
        Err(IrError("unknown tensor operation".into()))
    }
}

impl IndexData {
    pub(crate) fn decode(attrs: &AttributeDict) -> Result<Self> {
        Ok(Self {
            map: attrs
                .get::<IndexMap>(&ident!("map"))
                .cloned()
                .ok_or_else(|| IrError("missing index map".into()))?,
            full: attrs
                .get::<Dims>(&ident!("full"))
                .ok_or_else(|| IrError("missing full shape".into()))?
                .0
                .clone(),
            indices: attrs
                .get::<Dims>(&ident!("indices"))
                .ok_or_else(|| IrError("missing index shape".into()))?
                .0
                .clone(),
            dtype: attrs
                .get::<StringAttr>(&ident!("dtype"))
                .cloned()
                .ok_or_else(|| IrError("missing index dtype".into()))?
                .into(),
            bits: attrs
                .get::<Bits>(&ident!("bits"))
                .ok_or_else(|| IrError("missing index bits".into()))?
                .0
                .clone(),
        })
    }
}

#[pliron_type(
    name = "rivet.complex64",
    format,
    generate_get = true,
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug)]
pub(crate) struct Complex64Type;
#[pliron_type(
    name = "rivet.complex128",
    format,
    generate_get = true,
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug)]
pub(crate) struct Complex128Type;
