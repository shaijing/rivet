//! The catalog supplies each rule family, table slot and module path. Each
//! module owns its descriptor and the builder used to emit its derivative.

use super::RuleFamily;
pub(super) use super::trace::{Operand, Partial, Source, Trace};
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
    pub abstract_eval: AbstractEvalRule,
    pub jvp: JvpRule,
    pub batching: BatchingRule,
    pub jet: JetRule,
    pub partial_eval: PartialEvalRule,
    pub effects: EffectRule,
}

impl PrimitiveDef {
    const fn foldable(
        abstract_eval: AbstractEvalRule,
        batching: BatchingRule,
        jvp: JvpRule,
        jet: JetRule,
    ) -> Self {
        Self {
            abstract_eval,
            jvp,
            batching,
            jet,
            partial_eval: PartialEvalRule::Fold,
            effects: EffectRule::Pure,
        }
    }

    pub(super) const fn unary(jvp: JvpRule, jet: JetRule) -> Self {
        Self::foldable(AbstractEvalRule::Preserve, BatchingRule::Unary, jvp, jet)
    }

    pub(super) const fn binary(jvp: JvpRule, jet: JetRule) -> Self {
        Self::foldable(AbstractEvalRule::Binary, BatchingRule::Binary, jvp, jet)
    }

    pub(super) const fn reduction(jvp: JvpRule, jet: JetRule) -> Self {
        Self::foldable(AbstractEvalRule::Specific, BatchingRule::Reduce, jvp, jet)
    }

    pub(super) const fn linear_map(batching: BatchingRule) -> Self {
        Self::foldable(
            AbstractEvalRule::Specific,
            batching,
            JvpRule::Direct,
            JetRule::Linear,
        )
    }

    pub(super) const fn constant() -> Self {
        Self::foldable(
            AbstractEvalRule::Specific,
            BatchingRule::Shared,
            JvpRule::Zero,
            JetRule::Zero,
        )
    }

    pub(super) const fn builtin(self, family: RuleFamily) -> BuiltinRule {
        let (kinds, names, arity) = family.schema();
        self.jvp.check_arity(arity);
        BuiltinRule {
            family,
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
    ($($family:ident => $slot:literal $path:literal;)+) => {
        $(
            #[allow(non_snake_case)]
            #[path = $path]
            mod $family;
        )+

        // Wire order and public builtins() order differ. Discriminants reject
        // duplicate slots and const indexing rejects out-of-range slots.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum RuleFamily { $($family = $slot,)+ }

        pub(crate) static BUILTINS: [crate::ir::BuiltinRule; [$(RuleFamily::$family,)+].len()] = {
            let rows = [$(
                <$family::Rule as definitions::PrimitiveRule>::DEF.builtin(RuleFamily::$family),
            )+];
            let mut table = rows;
            let mut i = 0;
            while i < rows.len() {
                table[rows[i].family as usize] = rows[i];
                i += 1;
            }
            table
        };

        impl RuleFamily {
            pub(crate) fn partial(self, op: &crate::ir::Primitive, position: usize) -> trace::Partial {
                use definitions::PrimitiveRule;
                match self {
                    $(Self::$family => $family::Rule::partial(op, position),)+
                }
            }

            pub(crate) fn coefficient<T: trace::Trace>(
                self, trace: &mut T, operand: trace::Operand<'_>,
            ) -> crate::Result<T::Value> {
                use definitions::PrimitiveRule;
                match self {
                    $(Self::$family => $family::Rule::coefficient(trace, operand),)+
                }
            }

            pub(crate) fn fragment(self, ctx: crate::ir::linear::fragment::FragmentContext<'_>)
                -> crate::Result<crate::ir::linear::fragment::Fragment<usize>>
            {
                use definitions::PrimitiveRule;
                match self {
                    $(Self::$family => $family::Rule::fragment(ctx),)+
                }
            }
        }
    };
}
