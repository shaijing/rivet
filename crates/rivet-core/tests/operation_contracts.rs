use rivet_core::ops::{
    Arity, ArityRelation, IndexDirection, IndexMode, KernelSelector,
    OpKind::{self, *},
};
use std::collections::HashSet;

#[test]
fn signature_boundaries_and_correlated_counts() {
    for kind in [Meshgrid, CopyManyTo] {
        let schema = kind.schema();
        let sig = schema.signature();
        assert_eq!(sig.relation, ArityRelation::SameAsInputs);
        for n in [0, 1, 2, usize::MAX] {
            assert_eq!(sig.accepts(n, n), n > 0 || kind == CopyManyTo);
            assert!(!sig.accepts(n, n ^ 1));
            assert_eq!(sig, schema.device_signature().unwrap());
        }
    }
    assert!(!StackPadded.schema().accepts(0, 1));
    assert!(StackPadded.schema().accepts(1, 1));
    assert!(Call.schema().accepts(0, 17));
    assert_eq!(
        Gather.schema().device_signature().unwrap().operands,
        Arity::Fixed(2)
    );
    assert_eq!(
        IndexAdd.schema().device_signature().unwrap().operands,
        Arity::Fixed(3)
    );
    assert_eq!(
        OpKind::indexed(IndexMode::Gather, IndexDirection::Transpose),
        ScatterAdd
    );
    for kind in OpKind::ALL {
        let s = kind.schema();
        for arity in [s.operands, s.results] {
            if let Some(n) = arity.min().checked_sub(1) {
                assert!(!arity.accepts(n));
            }
            if let Some(n) = arity.max() {
                assert!(arity.accepts(n));
                assert!(!arity.accepts(n + 1));
            } else {
                assert!(arity.accepts(usize::MAX));
            }
        }
    }
}

#[test]
fn names_forms_and_reverse_edges_are_consistent() {
    for &(alias, kind) in OpKind::ALIASES {
        assert_eq!(OpKind::from_name(alias), Some(kind));
        assert!(kind.aliases().any(|name| name == alias));
        assert!(kind.has_device_api());
    }
    let indexed = OpKind::query(None, None, None, Some("rivet.index")).collect::<HashSet<_>>();
    assert_eq!(
        indexed,
        HashSet::from([Gather, IndexSelect, IndexAdd, ScatterAdd])
    );
    for &kind in OpKind::ALL {
        let schema = kind.schema();
        if kind.is_primitive() || kind.is_composite() {
            assert_ne!(
                schema.type_rule(),
                rivet_core::ops::TypeRule::Unknown,
                "{kind:?}"
            );
            assert_ne!(
                schema.shape_rule(),
                rivet_core::ops::ShapeRule::Unknown,
                "{kind:?}"
            );
        }
        for n in [0, 1, 2, 3, usize::MAX] {
            assert_eq!(
                kind.dialect_for(n).is_some(),
                schema.dialect.is_some() && schema.operands.accepts(n)
            );
        }
        if let KernelSelector::Shared(target) = schema.kernel_selector() {
            assert!(kind.depends_on(target));
        }
        for &dep in schema.dependencies() {
            assert!(dep.dependents(false).any(|k| k == kind));
        }
        assert_eq!(kind.leaf_kinds(), kind.leaves());
        assert!(!kind.depends_on(kind));
        assert_eq!(schema.runtime_reason().is_none(), kind.is_staged());
    }
    assert!(Div.dependents(true).any(|k| k == Rsqrt));
    assert!(!Div.dependents(false).any(|k| k == Rsqrt));
    assert_eq!(Rsqrt.leaf_kinds(), &[Sqrt, Scalar, Div]);
}
