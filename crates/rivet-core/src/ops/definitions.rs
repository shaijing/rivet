//! The manifest supplies only module paths and family identifiers. Each
//! module owns its descriptor and the builder used to emit its derivative.

pub(super) use super::RuleFamily;
use crate::ir::BuiltinRule;
pub(super) use crate::ir::{
    AbstractEvalRule, BatchingRule, EffectRule, JetRule, PartialEvalRule, linear::JvpRule,
};

/// Operator-local choices. Names, arity and kinds come from the wire schema.
pub(crate) struct PrimitiveDef {
    pub family: RuleFamily,
    pub abstract_eval: AbstractEvalRule,
    pub jvp: JvpRule,
    pub batching: BatchingRule,
    pub jet: JetRule,
    pub partial_eval: PartialEvalRule,
    pub effects: EffectRule,
}

impl PrimitiveDef {
    pub(super) const fn builtin(self) -> BuiltinRule {
        let (kinds, names, arity) = self.family.schema();
        self.jvp.check_arity(arity);
        BuiltinRule {
            family: self.family,
            kinds,
            names,
            arity,
            version: 1,
            abstract_eval: self.abstract_eval,
            linearize: self.jvp.linearize(),
            jvp: self.jvp,
            batching: self.batching,
            jet: self.jet,
            partial_eval: self.partial_eval,
            effects: self.effects,
        }
    }
}

macro_rules! define_primitives {
    ($($group:ident { $($family:ident => $module:ident),+ $(,)? })+) => {
        $(pub(crate) mod $group { $(pub(crate) mod $module;)+ })+

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum RuleFamily { $($($family,)+)+ }

        pub(crate) static BUILTINS: [crate::ir::BuiltinRule; [ $($(RuleFamily::$family,)+)+ ].len()] = [
            $($( {
                let def = $group::$module::DEF;
                assert!(def.family as usize == RuleFamily::$family as usize);
                def.builtin()
            }, )+)+
        ];
    };
}
