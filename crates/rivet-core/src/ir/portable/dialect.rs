use crate::ir::portable::{IrError, Result};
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

macro_rules! structural_op {
    (Bound $wire:literal)=>{
        #[pliron_op(name=$wire,format,verifier="succ")]
        struct BoundOp;
    };
    (Return $wire:literal)=>{structural_op!(@terminator ReturnOp $wire);};
    (Yield $wire:literal)=>{structural_op!(@terminator YieldOp $wire);};
    (@terminator $op:ident $wire:literal)=>{
        #[pliron_op(name=$wire,format,interfaces=[IsTerminatorInterface,NResultsInterface<0>],verifier="succ")]
        pub(crate) struct $op;
    };
    ($id:ident $wire:literal)=>{};
}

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

// Generate the dialect types and unit codecs from the same declarations
// that feed Primitive registration. Payload encoding remains local.
macro_rules! tensor_dialect {
    (plain { $( $unit:ident $pl:ident $name:literal $wire:literal $arity:literal $cat:ident $kernel:ident $effect:ident $impl:ident [$($iface:ident),*];)* }
     typed { $( $typed:ident $tpl:ident $tn:literal $tw:literal $ta:literal $tc:ident $tk:ident $te:ident $ti:ident;)* }
     packed { $( $family:ident $fpl:ident $fw:literal $fa:literal;)* }
     semantic { $( $id:ident $sn:literal $sw:literal $sc:ident $sk:ident $se:ident $si:ident, $sa:expr, $sr:expr;)* }
     composites $composites:tt special $special:tt) => {
        $(structural_op!($id $sw);)*
        $(tensor_op!($pl,$wire,$arity $(,$iface)*);)*
        $(tensor_op!($tpl,$tw,$ta);)*
        $(tensor_op!($fpl,$fw,$fa);)*

        /// A tensor operation's static payload. Shapes of cast, reshape and broadcast
        /// are carried by the SSA result type.
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        pub enum Op {
            Region(crate::ir::portable::RegionKind, Vec<crate::ir::portable::ExecutionPlan>),
            Bound,
            $($unit,)*
            Constant(Vec<u64>),
            Scalar(u64),
            Index(IndexData),
            IndexedAdd(IndexData),
            Special {
                name: String,
                parameters: Vec<u64>,
            },
            DeviceCopy(String),
            Factor(String),FactorJvp(String),FactorVjp(String),
            Powf(u64),
            Mean(Vec<usize>, bool),
            Min(Vec<usize>, bool),
            Max(Vec<usize>, bool),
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
        }

        impl Op {
            pub fn kind(&self) -> Result<crate::ir::portable::OpKind> {
                use crate::ir::portable::OpKind as K;
                Ok(match self {
                    $(Self::$unit => K::$unit,)*
                    $(Self::$typed{..}=>K::$typed,)*
                    Self::Bound => K::Bound,
                    Self::Region(k, _) => k.kind(),
                    Self::Index(data) | Self::IndexedAdd(data) => {
                        K::index(data.map.select, data.map.transpose)
                    }
                    Self::Special { name, .. } => K::from_name(name)
                        .filter(|k| {
                            k.schema().category == crate::ops::Category::Special
                                && k.schema().dialect.is_some()
                        })
                        .ok_or_else(|| IrError("unknown special function".into()))?,
                    Self::Random { distribution, .. } => K::from_name(distribution)
                        .filter(|k| matches!(k, K::RandomUniform | K::RandomNormal))
                        .ok_or_else(|| IrError("unknown random distribution".into()))?,
                })
            }
            fn decode_unit(ctx: &Context, ptr: Ptr<Operation>) -> Option<Self> {
                $(if Operation::get_op::<$pl>(ptr,ctx).is_some(){return Some(Self::$unit)})*
                None
            }
            pub(crate) fn build_many(
                self,
                ctx: &mut Context,
                source: usize,
                operands: Vec<Value>,
                types: Vec<TypeHandle>,
            ) -> Result<Ptr<Operation>> {
                let schema = self.kind()?.schema();
                if !schema.accepts(operands.len(), types.len()) {
                    return Err(IrError(format!(
                        "instruction {source}: invalid signature for {} (expected {} operands, {} results)",
                        schema.name, schema.operands, schema.results
                    )));
                }
                let (info, arity) = match self {
                    Self::Region(kind, bodies) => return kind.build(ctx, source, operands, types, bodies),
                    Self::Bound => (BoundOp::get_concrete_op_info(), operands.len()),
                    $(Self::$unit=>($pl::get_concrete_op_info(),$arity),)*
                    $(Self::$typed{..}=>($tpl::get_concrete_op_info(),$ta),)*
                    $(Self::$family{..}=>($fpl::get_concrete_op_info(),$fa),)*
                };
                if operands.len() != arity {
                    return Err(IrError(format!(
                        "instruction {source}: expected {arity} operands"
                    )));
                }
                let ptr = Operation::new(ctx, info, types, operands, vec![], 0);
                let mut op = ptr.deref_mut(ctx);
                op.attributes.set(ident!("source"), SourceIndex(source));
                self.write_attributes(&mut op.attributes);
                Ok(ptr)
            }
        }
    };
}
crate::ops::staged_operations!(tensor_dialect);

impl Op {
    pub(crate) fn project(&self, index: usize) -> Self {
        if index == 1
            && let Self::Region(crate::ir::portable::RegionKind::Scan(m), bodies) = self
        {
            return Self::Region(
                crate::ir::portable::RegionKind::Scan(crate::ir::portable::LoopInfo {
                    history: true,
                    ..*m
                }),
                bodies.clone(),
            );
        }
        self.clone()
    }
    pub(crate) fn write_attributes(self, attrs: &mut AttributeDict) {
        match self {
            Self::Constant(bits) => attrs.set(ident!("bits"), Bits(bits)),
            Self::Scalar(bits) | Self::Powf(bits) => attrs.set(ident!("bits"), Bits(vec![bits])),
            Self::Sum(dims, keep)
            | Self::Mean(dims, keep)
            | Self::Min(dims, keep)
            | Self::Max(dims, keep) => attrs.set(ident!("axes"), Axes { dims, keep }),
            Self::Permute(dims) => attrs.set(ident!("axes"), Axes { dims, keep: false }),
            Self::DeviceCopy(name)
            | Self::Factor(name)
            | Self::FactorJvp(name)
            | Self::FactorVjp(name) => attrs.set(ident!("function"), StringAttr::from(name)),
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
        if let Some(region) = crate::ir::portable::regions::decode(ctx, ptr)? {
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
        if Operation::get_op::<DeviceCopyOp>(ptr, ctx).is_some() {
            return Ok(Self::DeviceCopy(function()?));
        }
        if Operation::get_op::<FactorOp>(ptr, ctx).is_some() {
            return Ok(Self::Factor(function()?));
        }
        if Operation::get_op::<FactorJvpOp>(ptr, ctx).is_some() {
            return Ok(Self::FactorJvp(function()?));
        }
        if Operation::get_op::<FactorVjpOp>(ptr, ctx).is_some() {
            return Ok(Self::FactorVjp(function()?));
        }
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
        if let Some(unit) = Self::decode_unit(ctx, ptr) {
            return Ok(unit);
        }
        if Operation::get_op::<PowfOp>(ptr, ctx).is_some() {
            return Ok(Self::Powf(single()?));
        }
        if Operation::get_op::<MinOp>(ptr, ctx).is_some() {
            return Ok(Self::Min(axes()?.dims.clone(), axes()?.keep));
        }
        if Operation::get_op::<MaxOp>(ptr, ctx).is_some() {
            return Ok(Self::Max(axes()?.dims.clone(), axes()?.keep));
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
