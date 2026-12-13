//! Static choice of algorithms. The exhaustive Primitive match makes a
//! missing registration a build error. No global map is read by execution.
use super::Primitive;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbstractEvalRule {
    Preserve,
    Binary,
    Matrix,
    Specific,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearizeRule {
    Zero,
    Guard,
    Direct,
    Diagonal,
    Matrix,
    Branch,
    Checkpoint,
    Custom,
    Loop,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchingRule {
    Shared,
    Random,
    Select,
    Unary,
    Binary,
    Matrix,
    Reduce,
    Reshape,
    Permute,
    Broadcast,
    Index,
    IndexedAdd,
    Guard,
    Loop,
    Branch,
    Custom,
    Checkpoint,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JetRule {
    Zero,
    Linear,
    Sum,
    Product,
    Quotient,
    Chain,
    Guard,
    Inline,
    Branch,
    Custom,
    Unsupported,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartialEvalRule {
    Fold,
    Runtime,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectRule {
    Pure,
    Random,
    Guard,
    Loop,
    Branch,
    Checkpoint,
}

/// A family can have several attribute-dependent spellings. Index maps
/// have both unary (zero base) and binary (explicit base) forms.
#[derive(Debug, Clone, Copy)]
pub struct BuiltinRule {
    pub names: &'static [&'static str],
    pub version: u64,
    pub arity: Option<usize>,
    pub abstract_eval: AbstractEvalRule,
    pub linearize: LinearizeRule,
    pub batching: BatchingRule,
    pub jet: JetRule,
    pub partial_eval: PartialEvalRule,
    pub effects: EffectRule,
    pub kinds: &'static [OpKind],
    pub(in crate::ir) family: RuleFamily,
}
use rivet_ops::{Arity, OpKind};

// The codec and the semantic identity are generated together. Several wire
// operations encode families whose identity depends on their attributes.
macro_rules! bindings {
    (plain { $( $unit:ident $pl:ident $name:literal $wire:literal $n:literal $cat:ident $ke:ident $eff:ident $route:ident $iface:tt;)* }
     typed { $( $typed:ident $tpl:ident $tn:literal $tw:literal $ta:literal $tc:ident $tk:ident $te:ident $ti:ident;)* }
     packed $packed:tt semantic $semantic:tt composites $composites:tt special $special:tt) => {
        impl Primitive {
            pub fn kind(&self)->OpKind{
                match self {
                    $(Self::$unit=>OpKind::$unit,)*
                    $(Self::$typed{..}=>OpKind::$typed,)*
                    Self::Loop(l)=>l.region_kind().kind(),
                    Self::Branch(b)=>b.kind(),
                    Self::Custom(c)=>c.region().0.kind(),
                    Self::Index(a)|Self::IndexedAdd(a)=>a.kind(),
                    Self::Remat(_)=>OpKind::Checkpoint,
                    Self::Random(d)=>d.kind(),
                    Self::Special(s)=>s.kind(),
                }
            }
            fn family(&self)->RuleFamily{
                match self {
                    $(Self::$unit=>RuleFamily::$unit,)*
                    $(Self::$typed{..}=>RuleFamily::$typed,)*
                    Self::Loop(_)=>RuleFamily::Loop,Self::Branch(_)=>RuleFamily::Branch,
                    Self::Custom(_)=>RuleFamily::Custom,Self::Remat(_)=>RuleFamily::Checkpoint,
                    Self::Index(_)=>RuleFamily::Index,Self::IndexedAdd(_)=>RuleFamily::IndexedAdd,
                    Self::Random(_)=>RuleFamily::Random,Self::Special(_)=>RuleFamily::Special,
                }
            }
            pub fn from_name(name:&str)->Option<Self>{
                match name { $($name=>Some(Self::$unit),)+ _=>crate::Special::from_name(name).map(Self::Special) }
            }
            pub(in crate::ir) fn unit_op(&self)->Option<rivet_ir::Op>{
                match self { $(Self::$unit=>Some(rivet_ir::Op::$unit),)+ _=>None }
            }
            pub(in crate::ir) fn from_unit(op:rivet_ir::Op)->Option<Self>{
                match op { $(rivet_ir::Op::$unit=>Some(Self::$unit),)+ _=>None }
            }
        }
    }
}
rivet_ops::staged_operations!(bindings);

macro_rules! kinds {
    ($family:ident)=>{&[OpKind::$family]};
    ($family:ident special)=>{rivet_ops::SPECIAL_KINDS};
    ($family:ident [$($op:ident),+])=>{&[$(OpKind::$op),+]};
}
macro_rules! names {
    ($family:ident)=>{&[OpKind::$family.name()]};
    ($family:ident special)=>{rivet_ops::SPECIAL_NAMES};
    ($family:ident [$($op:ident),+])=>{&[$(OpKind::$op.name()),+]};
}
macro_rules! policies {
    ($($family:ident $(($kinds:tt))? => $infer:ident, $linear:ident, $batch:ident, $jet:ident, $partial:ident, $effects:ident;)+) => {
        #[derive(Clone,Copy,Debug,PartialEq,Eq)]
        pub(in crate::ir) enum RuleFamily { $($family),+ }
        pub const BUILTINS:&[BuiltinRule]=&[$(BuiltinRule {
            family:RuleFamily::$family, names:names!($family $($kinds)?), kinds:kinds!($family $($kinds)?),
            version:1, arity:family_arity(RuleFamily::$family,kinds!($family $($kinds)?)),
            abstract_eval:AbstractEvalRule::$infer, linearize:LinearizeRule::$linear,
            batching:BatchingRule::$batch, jet:JetRule::$jet,
            partial_eval:PartialEvalRule::$partial, effects:EffectRule::$effects,
        }),+];
    }
}
// Rule families select algorithms. In particular a zero-base transpose and
// an explicit-base update implement the same semantic kind at different arities.
policies! {
    Add => Binary, Direct, Binary, Sum, Fold, Pure;
    Sub => Binary, Direct, Binary, Sum, Fold, Pure;
    Mul => Binary, Direct, Binary, Product, Fold, Pure;
    Div => Binary, Diagonal, Binary, Quotient, Fold, Pure;
    Pow => Binary, Diagonal, Binary, Chain, Fold, Pure;
    Atan2 => Binary, Diagonal, Binary, Chain, Fold, Pure;
    Hypot => Binary, Diagonal, Binary, Chain, Fold, Pure;
    Minimum => Binary, Diagonal, Binary, Chain, Fold, Pure;
    Maximum => Binary, Diagonal, Binary, Chain, Fold, Pure;
    Abs => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    WhereCond => Specific, Diagonal, Select, Chain, Fold, Pure;
    Matmul => Matrix, Matrix, Matrix, Product, Fold, Pure;
    Neg => Preserve, Direct, Unary, Linear, Fold, Pure;
    Sin => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Cos => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Exp => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Log => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Tanh => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Sqrt => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Sigmoid => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Less => Binary, Zero, Binary, Zero, Fold, Pure;
    Eq => Binary, Zero, Binary, Zero, Fold, Pure;
    Ne => Binary, Zero, Binary, Zero, Fold, Pure;
    Le => Binary, Zero, Binary, Zero, Fold, Pure;
    Ge => Binary, Zero, Binary, Zero, Fold, Pure;
    LoopGuard => Specific, Guard, Guard, Guard, Runtime, Guard;
    LoopIndex => Preserve, Zero, Unary, Zero, Runtime, Guard;
    StopGradient => Preserve, Zero, Unary, Zero, Fold, Pure;
    Constant => Specific, Zero, Shared, Zero, Fold, Pure;
    Scalar => Specific, Zero, Shared, Zero, Fold, Pure;
    Random([RandomUniform, RandomNormal]) => Specific, Zero, Random, Zero, Runtime, Random;
    Checkpoint => Specific, Checkpoint, Checkpoint, Inline, Runtime, Checkpoint;
    Loop([Scan, While, For]) => Specific, Loop, Loop, Unsupported, Runtime, Loop;
    Branch([Cond, Switch]) => Specific, Branch, Branch, Branch, Runtime, Branch;
    Custom([CustomJvp, CustomVjp, FirstOnly]) => Specific, Custom, Custom, Custom, Runtime, Pure;
    Index([IndexSelect, Gather, IndexAdd, ScatterAdd]) => Specific, Direct, Index, Linear, Fold, Pure;
    IndexedAdd([IndexAdd, ScatterAdd]) => Specific, Direct, IndexedAdd, Sum, Fold, Pure;
    Special(special) => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Powf => Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Sum => Specific, Direct, Reduce, Linear, Fold, Pure;
    Mean => Specific, Diagonal, Reduce, Linear, Fold, Pure;
    Min => Specific, Diagonal, Reduce, Chain, Fold, Pure;
    Max => Specific, Diagonal, Reduce, Chain, Fold, Pure;
    Reshape => Specific, Direct, Reshape, Linear, Fold, Pure;
    Permute => Specific, Direct, Permute, Linear, Fold, Pure;
    Broadcast => Specific, Direct, Broadcast, Linear, Fold, Pure;
    Cast => Specific, Direct, Unary, Linear, Fold, Pure;
}
const fn family_arity(family: RuleFamily, kinds: &[OpKind]) -> Option<usize> {
    match family {
        RuleFamily::IndexedAdd => Some(2),
        RuleFamily::Loop | RuleFamily::Branch | RuleFamily::Custom => None,
        _ => match kinds[0].schema().operands {
            Arity::Fixed(n) => Some(n),
            _ => None,
        },
    }
}
impl Primitive {
    pub fn name(&self) -> &'static str {
        self.kind().name()
    }
    pub fn rule(&self) -> &'static BuiltinRule {
        &BUILTINS[self.family() as usize]
    }
    pub fn arity(&self) -> usize {
        match self {
            Self::Loop(l) => l.arity(),
            Self::Custom(c) => c.arity(),
            Self::Branch(b) => b.arity(),
            _ => self.rule().arity.expect("fixed primitive arity"),
        }
    }
    pub(in crate::ir) fn stops_input(&self, pos: usize) -> bool {
        match self.rule().linearize {
            LinearizeRule::Zero => true,
            LinearizeRule::Guard | LinearizeRule::Branch | LinearizeRule::Custom => pos == 0,
            LinearizeRule::Loop => {
                matches!(self,Self::Loop(l) if !l.scan() && (pos==1||(!l.info.counted&&pos==2)))
            }
            _ => matches!(self, Self::Powf(0.)) || (matches!(self, Self::WhereCond) && pos == 0),
        }
    }
}
