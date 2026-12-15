//! The manifest supplies only module paths and family identifiers. Each
//! module owns its descriptor and the builder used to emit its derivative.

pub(super) use super::{
    RuleFamily,
    trace::{Operand, Partial, Source, Trace},
};
use crate::ir::BuiltinRule;
pub(super) use crate::ir::{
    AbstractEvalRule, BatchingRule, EffectRule, JetRule, PartialEvalRule, linear::JvpRule,
};
use crate::{
    Result,
    ir::{
        Primitive,
        linear::fragment::{Fragment, FragmentContext},
    },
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

/// Only metadata is stored in BUILTINS. The manifest dispatches methods
/// by family so a new trace needs no additional registry entries.
pub(crate) trait PrimitiveRule {
    const DEF: PrimitiveDef;

    fn partial(_op: &Primitive, _position: usize) -> Partial {
        Partial::Scale
    }

    fn coefficient<T: Trace>(_trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        Err(crate::Error::InvalidArgument {
            op: operand.op.name(),
            reason: "missing coefficient rule",
        })
    }

    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
        Err(crate::Error::InvalidArgument {
            op: ctx.op.name(),
            reason: "missing linear fragment",
        })
    }
}

macro_rules! define_primitives {
    ($($group:ident { $($family:ident => $module:ident),+ $(,)? })+) => {
        $(pub(crate) mod $group { $(pub(crate) mod $module;)+ })+

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum RuleFamily { $($($family,)+)+ }

        pub(crate) static BUILTINS: [crate::ir::BuiltinRule; [ $($(RuleFamily::$family,)+)+ ].len()] = [
            $($( {
                let def = <$group::$module::Rule as definitions::PrimitiveRule>::DEF;
                assert!(def.family as usize == RuleFamily::$family as usize);
                def.builtin()
            }, )+)+
        ];

        impl RuleFamily {
            pub(crate) fn partial(self, op: &crate::ir::Primitive, position: usize) -> trace::Partial {
                use definitions::PrimitiveRule;
                match self {
                    $($(Self::$family => $group::$module::Rule::partial(op, position),)+)+
                }
            }

            pub(crate) fn coefficient<T: trace::Trace>(
                self, trace: &mut T, operand: trace::Operand<'_>,
            ) -> crate::Result<T::Value> {
                use definitions::PrimitiveRule;
                match self {
                    $($(Self::$family => $group::$module::Rule::coefficient(trace, operand),)+)+
                }
            }

            pub(crate) fn fragment(self, ctx: crate::ir::linear::fragment::FragmentContext<'_>)
                -> crate::Result<crate::ir::linear::fragment::Fragment<usize>>
            {
                use definitions::PrimitiveRule;
                match self {
                    $($(Self::$family => $group::$module::Rule::fragment(ctx),)+)+
                }
            }
        }
    };
}
