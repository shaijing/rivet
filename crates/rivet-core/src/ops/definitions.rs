//! The manifest supplies only module paths and family identifiers. Each
//! module owns its descriptor and the builder used to emit its derivative.
macro_rules! define_primitives {
    ($($group:ident { $($family:ident => $module:ident),+ $(,)? })+) => {
        $(pub(crate) mod $group { $(pub(crate) mod $module;)+ })+

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum RuleFamily { $($($family,)+)+ }

        pub(crate) static BUILTINS: [crate::ir::BuiltinRule; [ $($(RuleFamily::$family,)+)+ ].len()] = [
            $($( {
                let def = $group::$module::DEF;
                assert!(def.family as usize == RuleFamily::$family as usize);
                def
            }, )+)+
        ];

        pub(crate) fn coefficient<V>(
            op: &crate::ir::Primitive, position: usize, input: &crate::ir::TensorSpec,
            read: impl FnMut(crate::ir::linear::nonlinear::Source) -> crate::Result<V>,
            bind: impl FnMut(crate::ir::Primitive, &[&V]) -> crate::Result<V>,
        ) -> crate::Result<V> {
            match op.rule().family {
                $($(RuleFamily::$family => $group::$module::coefficient(op, position, input, read, bind),)+)+
            }
        }
    };
}

macro_rules! primitive {
    ($family:ident, infer $infer:ident, jvp $linear:ident => $builder:ident($emit:expr),
        batch $batch:ident, jet $jet:ident, partial $partial:ident, effects $effects:ident $(,)?) => {
        pub(crate) const DEF: crate::ir::BuiltinRule = {
            use crate::ir::{AbstractEvalRule, BatchingRule, BuiltinRule, EffectRule,
                            JetRule, LinearizeRule, PartialEvalRule};
            let family = crate::ops::RuleFamily::$family;
            let (kinds, names, arity) = family.schema();
            BuiltinRule {
                family, kinds, names, arity, version: 1,
                abstract_eval: AbstractEvalRule::$infer,
                linearize: LinearizeRule::$linear,
                jvp: primitive!(@builder $builder $emit),
                batching: BatchingRule::$batch,
                jet: JetRule::$jet,
                partial_eval: PartialEvalRule::$partial,
                effects: EffectRule::$effects,
            }
        };
        primitive!(@coefficient $linear);
    };
    (@builder fragment $emit:expr) => { crate::ir::linear::JvpRule::Direct($emit) };
    (@builder emit $emit:expr) => { crate::ir::linear::JvpRule::Emit($emit) };
    (@coefficient Diagonal) => {};
    (@coefficient $kind:ident) => {
        pub(crate) use crate::ir::linear::nonlinear::unsupported as coefficient;
    };
}
