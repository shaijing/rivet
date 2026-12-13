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
    pub(in crate::ir) kind: Kind,
}
// A unit variant has the same spelling in the portable dialect. Generate
// both directions of the codec and the public name constructor together.
macro_rules! rules {
    (plain { $($unit:ident: $name:literal, $n:literal, $a:ident, $l:ident, $b:ident, $j:ident, $p:ident, $e:ident;)+ }
     attributed { $($payload:tt)* }) => {
        rules!(@table
            $($unit: P::$unit => &[$name], Some($n), $a,$l,$b,$j,$p,$e;)+
            $($payload)*
        );
        impl Primitive {
            /// Construct an attribute-free built-in by its registered name.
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
    };
    (@table $($kind:ident: $pattern:pat => $names:expr, $arity:expr, $infer:ident,
        $linear:ident, $batch:ident, $jet:ident, $partial:ident, $effects:ident;)+) => {
        #[derive(Clone,Copy,Debug,PartialEq,Eq)]
        pub(in crate::ir) enum Kind { $($kind),+ }
        pub const BUILTINS:&[BuiltinRule]=&[$(BuiltinRule {
            kind:Kind::$kind, names:$names, version:1, arity:$arity,
            abstract_eval:AbstractEvalRule::$infer, linearize:LinearizeRule::$linear,
            batching:BatchingRule::$batch, jet:JetRule::$jet,
            partial_eval:PartialEvalRule::$partial, effects:EffectRule::$effects,
        }),+];
        impl Primitive {
            #[inline]
            pub fn rule(&self)->&'static BuiltinRule {
                let kind=match self { $($pattern=>Kind::$kind),+ };
                &BUILTINS[kind as usize]
            }
        }
    };
}
use Primitive as P;
// Name, arity, abstract evaluation, linearization, batching, jet,
// partial evaluation and effects. Each row must specify every policy.
rules! {
  plain {
    Add: "add", 2, Binary, Direct, Binary, Sum, Fold, Pure;
    Sub: "sub", 2, Binary, Direct, Binary, Sum, Fold, Pure;
    Mul: "mul", 2, Binary, Direct, Binary, Product, Fold, Pure;
    Div: "div", 2, Binary, Diagonal, Binary, Quotient, Fold, Pure;
    Pow: "pow", 2, Binary, Diagonal, Binary, Chain, Fold, Pure;
    Atan2: "atan2", 2, Binary, Diagonal, Binary, Chain, Fold, Pure;
    Hypot: "hypot", 2, Binary, Diagonal, Binary, Chain, Fold, Pure;
    Matmul: "matmul", 2, Matrix, Matrix, Matrix, Product, Fold, Pure;
    Neg: "neg", 1, Preserve, Direct, Unary, Linear, Fold, Pure;
    Sin: "sin", 1, Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Cos: "cos", 1, Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Exp: "exp", 1, Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Log: "log", 1, Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Tanh: "tanh", 1, Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Sqrt: "sqrt", 1, Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Sigmoid: "sigmoid", 1, Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Less: "lt", 2, Binary, Zero, Binary, Zero, Fold, Pure;
    LoopGuard: "loop_guard", 2, Specific, Guard, Guard, Guard, Runtime, Guard;
    LoopIndex: "loop_index", 1, Preserve, Zero, Unary, Zero, Runtime, Guard;
    StopGradient: "stop_gradient", 1, Preserve, Zero, Unary, Zero, Fold, Pure;
  }
  attributed {
    Constant: P::Constant(_) => &["constant"], Some(0), Specific, Zero, Shared, Zero, Fold, Pure;
    Scalar: P::Scalar(..) => &["scalar"], Some(0), Specific, Zero, Shared, Zero, Fold, Pure;
    Random: P::Random(_) => &["random_uniform","random_normal"], Some(0), Specific, Zero, Random, Zero, Runtime, Random;
    Checkpoint: P::Remat(_) => &["checkpoint"], Some(1), Specific, Checkpoint, Checkpoint, Inline, Runtime, Checkpoint;
    Loop: P::Loop(_) => &["scan","while","for"], None, Specific, Loop, Loop, Unsupported, Runtime, Loop;
    Branch: P::Branch(_) => &["cond","switch"], None, Specific, Branch, Branch, Branch, Runtime, Branch;
    Custom: P::Custom(_) => &["custom_jvp","custom_vjp","first_order_only"], None, Specific, Custom, Custom, Custom, Runtime, Pure;
    Index: P::Index(_) => &["index_select","gather","index_add","scatter_add"], Some(1), Specific, Direct, Index, Linear, Fold, Pure;
    IndexedAdd: P::IndexedAdd(_) => &["index_add","scatter_add"], Some(2), Specific, Direct, IndexedAdd, Sum, Fold, Pure;
    Special: P::Special(_) => crate::Special::NAMES, Some(1), Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Powf: P::Powf(_) => &["powf"], Some(1), Preserve, Diagonal, Unary, Chain, Fold, Pure;
    Sum: P::Sum(..) => &["sum"], Some(1), Specific, Direct, Reduce, Linear, Fold, Pure;
    Mean: P::Mean(..) => &["mean"], Some(1), Specific, Diagonal, Reduce, Linear, Fold, Pure;
    Reshape: P::Reshape(_) => &["reshape"], Some(1), Specific, Direct, Reshape, Linear, Fold, Pure;
    Permute: P::Permute(_) => &["permute"], Some(1), Specific, Direct, Permute, Linear, Fold, Pure;
    Broadcast: P::Broadcast(_) => &["broadcast"], Some(1), Specific, Direct, Broadcast, Linear, Fold, Pure;
    Cast: P::Cast(_) => &["cast"], Some(1), Specific, Direct, Unary, Linear, Fold, Pure;
  }
}

impl Primitive {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Loop(l) => l.name(),
            Self::Custom(c) => c.name(),
            Self::Branch(b) => b.name(),
            Self::Index(a) | Self::IndexedAdd(a) => a.name(),
            Self::Random(r) => r.name(),
            Self::Special(s) => s.name(),
            _ => self.rule().names[0],
        }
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
            _ => matches!(self, Self::Powf(0.)),
        }
    }
}
