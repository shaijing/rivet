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
    Factor,
    FirstOrder,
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
    Factor,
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
    Transfer,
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
    pub(crate) family: RuleFamily,
    pub(crate) jvp: crate::ir::linear::JvpRule,
}
use crate::ops::OpKind;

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
            pub fn from_name(name:&str)->Option<Self>{
                match name { $($name=>Some(Self::$unit),)+ _=>crate::Special::from_name(name).map(Self::Special) }
            }
            pub(in crate::ir) fn unit_op(&self)->Option<crate::ir::portable::Op>{
                match self { $(Self::$unit=>Some(crate::ir::portable::Op::$unit),)+ _=>None }
            }
            pub(in crate::ir) fn from_unit(op:crate::ir::portable::Op)->Option<Self>{
                match op { $(crate::ir::portable::Op::$unit=>Some(Self::$unit),)+ _=>None }
            }
        }
    }
}
crate::ops::staged_operations!(bindings);

macro_rules! kinds {
    ($family:ident)=>{&[OpKind::$family]};
    ($family:ident special)=>{crate::ops::SPECIAL_KINDS};
    ($family:ident [$($op:ident),+])=>{&[$(OpKind::$op),+]};
}
macro_rules! names {
    ($family:ident)=>{&[OpKind::$family.name()]};
    ($family:ident special)=>{crate::ops::SPECIAL_NAMES};
    ($family:ident [$($op:ident),+])=>{&[$(OpKind::$op.name()),+]};
}
pub(crate) use crate::ops::{BUILTINS, RuleFamily};

macro_rules! families {
    ($( $(#[$doc:meta])* $family:ident $variant:ident $(($($field:ty),+))? $(kinds $kinds:tt)? arity $arity:expr;)+) => {
        impl Primitive {
            fn family(&self) -> RuleFamily {
                match self { $(Self::$variant { .. } => RuleFamily::$family,)+ }
            }
        }
        impl RuleFamily {
            pub(crate) const fn schema(self) -> (&'static [OpKind], &'static [&'static str], Option<usize>) {
                match self {
                    $(Self::$family => const { (kinds!($family $($kinds)?), names!($family $($kinds)?), $arity) },)+
                }
            }
        }
    }
}
crate::ops::primitive_declarations!(families);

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
        use crate::{ir::linear::JvpRule, ops::trace::Partial};
        match self.rule().jvp {
            JvpRule::Zero => true,
            JvpRule::Guard | JvpRule::Branch | JvpRule::Custom => pos == 0,
            JvpRule::Loop => {
                matches!(self,Self::Loop(l) if !l.scan() && (pos==1||(!l.info.counted&&pos==2)))
            }
            JvpRule::Diagonal => self.rule().family.partial(self, pos) == Partial::Zero,
            _ => false,
        }
    }
}
