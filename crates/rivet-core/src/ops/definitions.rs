//! The catalog supplies each rule family, table slot and module path. Each
//! module owns its descriptor and the builder used to emit its derivative.

use super::RuleFamily;
pub(super) use super::trace::{Operand, Partial, Source, Trace};
use crate::ir::BuiltinRule;
pub(super) use crate::ir::batch::BatchContext;
pub(super) use crate::ir::jet::{JetTrace, Term};
pub(super) use crate::ir::linear::{ProductTerm, TangentId};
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

    const fn check_rules(&self, arity: Option<usize>) {
        use AbstractEvalRule as A;
        use BatchingRule as B;
        use JetRule as J;

        self.jvp.check_arity(arity);
        let valid = match self.abstract_eval {
            A::Preserve => matches!(arity, Some(1)),
            A::Binary | A::Matrix => matches!(arity, Some(2)),
            A::Specific => true,
        };
        assert!(valid, "abstract evaluation rule arity mismatch");

        let valid = match self.batching {
            B::Shared | B::Random => matches!(arity, Some(0)),
            B::Unary
            | B::Reduce
            | B::Reshape
            | B::Permute
            | B::Broadcast
            | B::Index
            | B::Checkpoint => matches!(arity, Some(1)),
            B::Binary | B::Matrix | B::IndexedAdd | B::Guard | B::Factor => {
                matches!(arity, Some(2))
            }
            B::Select => matches!(arity, Some(3)),
            B::Loop | B::Branch | B::Custom => arity.is_none(),
        };
        assert!(valid, "batching rule arity mismatch");

        let valid = match self.jet {
            J::Linear | J::Inline => matches!(arity, Some(1)),
            J::Sum | J::Product | J::Quotient | J::Guard => matches!(arity, Some(2)),
            J::Chain => matches!(arity, Some(1..)),
            J::Branch | J::Custom => arity.is_none(),
            J::Zero | J::Unsupported => true,
        };
        assert!(valid, "jet rule arity mismatch");
        if matches!(self.jet, J::Chain | J::Quotient) {
            assert!(
                matches!(self.jvp, JvpRule::Diagonal),
                "nonlinear jet requires a coefficient rule"
            );
        }
    }

    const fn check_effects(&self, schema: crate::Effects) {
        use crate::Effects as E;
        use EffectRule as R;
        let valid = match self.effects {
            R::Pure => matches!(schema, E::Pure),
            R::Random => matches!(schema, E::Random),
            R::Transfer => matches!(schema, E::Transfer),
            R::Guard => matches!(schema, E::Guard),
            R::Loop | R::Branch | R::Checkpoint => matches!(schema, E::Nested),
        };
        assert!(valid, "primitive effects disagree with schema");
        if matches!(self.partial_eval, PartialEvalRule::Fold) {
            assert!(
                matches!(self.effects, R::Pure),
                "cannot fold an effectful primitive"
            );
        }
    }

    pub(super) const fn builtin(self, family: RuleFamily) -> BuiltinRule {
        let (kinds, names, arity) = family.schema();
        self.check_rules(arity);
        let mut i = 0;
        while i < kinds.len() {
            self.check_effects(kinds[i].schema().effects);
            i += 1;
        }
        BuiltinRule {
            family,
            kinds,
            names,
            arity,
            version: 1,
            abstract_eval: self.abstract_eval,
            linearize: self.jvp.linearize(self.abstract_eval),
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
}

/// The catalog dispatches with REQUIRED derived from each concrete DEF.
/// Operators implement only the default (true) case. The blanket false
/// cases keep dispatch exhaustive without supplying a required method.
pub(crate) trait DiagonalRule<const REQUIRED: bool = true>: PrimitiveRule {
    fn partial(_op: &Primitive, _position: usize) -> Partial<'_> {
        Partial::Scale
    }

    fn coefficient<T: Trace>(trace: &mut T, operand: Operand<'_>) -> Result<T::Value>;

    fn jet_coefficient(trace: &mut JetTrace<'_, '_>, operand: Operand<'_>) -> Result<usize> {
        Self::coefficient(trace, operand)
    }

    fn jet_term(trace: &mut JetTrace<'_, '_>, op: &Primitive, order: usize) -> Result<Term> {
        if op.arity() == 1 {
            match Self::partial(op, 0) {
                Partial::Zero => return Ok(None),
                Partial::Identity => return trace.term(0, order),
                Partial::ScaleThenSum(axes, keep) => {
                    return trace.chain(order)?.map(|v| v.sum(axes, keep)).transpose();
                }
                _ => {}
            }
        }
        trace.chain(order)
    }
}

pub(crate) trait FragmentRule<const REQUIRED: bool = true>: PrimitiveRule {
    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>>;
}

impl<R: PrimitiveRule> DiagonalRule<false> for R {
    fn coefficient<T: Trace>(_trace: &mut T, operand: Operand<'_>) -> Result<T::Value> {
        Err(crate::Error::InvalidArgument {
            op: operand.op.name(),
            reason: "missing coefficient rule",
        })
    }
}

impl<R: PrimitiveRule> FragmentRule<false> for R {
    fn fragment(ctx: FragmentContext<'_>) -> Result<Fragment<usize>> {
        Err(crate::Error::InvalidArgument {
            op: ctx.op.name(),
            reason: "missing linear fragment",
        })
    }
}

pub(crate) trait BilinearRule<const REQUIRED: bool = true>: PrimitiveRule {
    fn product_term(term: ProductTerm<'_>, position: usize) -> Result<TangentId>;
}

impl<R: PrimitiveRule> BilinearRule<false> for R {
    fn product_term(_: ProductTerm<'_>, _: usize) -> Result<TangentId> {
        unreachable!("non-bilinear rule")
    }
}

impl BatchingRule {
    pub(crate) const fn operator_local(self) -> bool {
        use BatchingRule::*;
        match self {
            Select | Matrix | Reduce | Reshape | Permute | Broadcast | Index | IndexedAdd => true,
            Shared | Random | Unary | Binary | Factor | Guard | Loop | Branch | Custom
            | Checkpoint => false,
        }
    }
}

pub(crate) trait BatchRule<const REQUIRED: bool = true>: PrimitiveRule {
    fn batch(ctx: BatchContext<'_>) -> Result<crate::ir::Expr>;
}

impl<R: PrimitiveRule> BatchRule<false> for R {
    fn batch(_: BatchContext<'_>) -> Result<crate::ir::Expr> {
        unreachable!("shared batching rule")
    }
}

// Reductions preserve the new leading lane dimension and shift every
// logical reduction axis by one. Keep the constructor statically typed.
macro_rules! batch_reduction {
    ($variant:ident) => {
        impl BatchRule for Rule {
            fn batch(ctx: BatchContext<'_>) -> crate::Result<crate::ir::Expr> {
                use crate::ir::Primitive::$variant;
                let $variant(axes, keep) = ctx.op() else {
                    unreachable!("registered primitive family")
                };
                let shifted = axes.iter().map(|&a| a + 1).collect();
                let x = &ctx.input(0).expr;
                x.bind($variant(shifted, *keep), &[x])
            }
        }
    };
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

        // JVP and Jet must use the same operator-local coefficient rule.
        macro_rules! dispatch_diagonal {
            ($id:expr, $method:ident $args:tt) => {{
                use definitions::PrimitiveRule;
                match $id {
                    $(Self::$family => <$family::Rule as definitions::DiagonalRule<{
                        matches!($family::Rule::DEF.jvp, definitions::JvpRule::Diagonal)
                    }>>::$method $args,)+
                }
            }};
        }

        impl RuleFamily {
            pub(crate) fn product_term(self, term: definitions::ProductTerm<'_>, position: usize) -> crate::Result<definitions::TangentId> {
                use definitions::PrimitiveRule;
                match self {
                    $(Self::$family => <$family::Rule as definitions::BilinearRule<{
                        matches!($family::Rule::DEF.jvp, definitions::JvpRule::Bilinear)
                    }>>::product_term(term, position),)+
                }
            }

            pub(crate) fn batch(self, ctx: definitions::BatchContext<'_>) -> crate::Result<crate::ir::Expr> {
                use definitions::PrimitiveRule;
                match self {
                    $(Self::$family => <$family::Rule as definitions::BatchRule<{
                        $family::Rule::DEF.batching.operator_local()
                    }>>::batch(ctx),)+
                }
            }

            pub(crate) fn partial(self, op: &crate::ir::Primitive, position: usize) -> trace::Partial<'_> {
                dispatch_diagonal!(self, partial(op, position))
            }

            pub(crate) fn coefficient<T: trace::Trace>(
                self, trace: &mut T, operand: trace::Operand<'_>,
            ) -> crate::Result<T::Value> {
                dispatch_diagonal!(self, coefficient(trace, operand))
            }

            pub(crate) fn jet_coefficient(self, trace: &mut definitions::JetTrace<'_, '_>, operand: trace::Operand<'_>) -> crate::Result<usize> {
                dispatch_diagonal!(self, jet_coefficient(trace, operand))
            }

            pub(crate) fn jet_term(self, trace: &mut definitions::JetTrace<'_, '_>, op: &crate::ir::Primitive, order: usize) -> crate::Result<definitions::Term> {
                dispatch_diagonal!(self, jet_term(trace, op, order))
            }

            pub(crate) fn fragment(self, ctx: crate::ir::linear::fragment::FragmentContext<'_>)
                -> crate::Result<crate::ir::linear::fragment::Fragment<usize>>
            {
                use definitions::PrimitiveRule;
                match self {
                    $(Self::$family => <$family::Rule as definitions::FragmentRule<{
                        matches!($family::Rule::DEF.jvp, definitions::JvpRule::Direct)
                    }>>::fragment(ctx),)+
                }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "JVP rule arity mismatch")]
    fn first_order_requires_two_operands() {
        JvpRule::FirstOrder.check_arity(Some(1));
    }

    #[test]
    #[should_panic(expected = "abstract evaluation rule arity mismatch")]
    fn preserve_requires_one_operand() {
        PrimitiveDef::unary(JvpRule::Zero, JetRule::Zero).builtin(RuleFamily::Add);
    }

    #[test]
    #[should_panic(expected = "batching rule arity mismatch")]
    fn select_requires_three_operands() {
        let mut def = PrimitiveDef::binary(JvpRule::Zero, JetRule::Zero);
        def.batching = BatchingRule::Select;
        def.builtin(RuleFamily::Add);
    }

    #[test]
    #[should_panic(expected = "jet rule arity mismatch")]
    fn product_requires_two_operands() {
        PrimitiveDef::unary(JvpRule::Diagonal, JetRule::Product).builtin(RuleFamily::Sin);
    }

    #[test]
    #[should_panic(expected = "nonlinear jet requires a coefficient rule")]
    fn chain_requires_diagonal_jvp() {
        PrimitiveDef::unary(JvpRule::Direct, JetRule::Chain).builtin(RuleFamily::Neg);
    }

    #[test]
    #[should_panic(expected = "primitive effects disagree with schema")]
    fn random_draw_cannot_be_pure() {
        let mut def = PrimitiveDef::constant();
        def.batching = BatchingRule::Random;
        def.builtin(RuleFamily::Random);
    }

    #[test]
    #[should_panic(expected = "cannot fold an effectful primitive")]
    fn random_draw_cannot_be_folded() {
        let mut def = PrimitiveDef::constant();
        def.batching = BatchingRule::Random;
        def.effects = EffectRule::Random;
        def.builtin(RuleFamily::Random);
    }
}
