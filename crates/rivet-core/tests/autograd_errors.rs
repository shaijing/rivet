#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Error,
    autograd::{AutogradError, AutogradErrorKind},
};

#[test]
fn diagnostics_preserve_kind_and_context_in_core_errors() {
    use AutogradErrorKind::*;
    for (kind, code) in [
        (NoGraph, "NoGraph"),
        (InvalidLeaf, "InvalidLeaf"),
        (SeedMismatch, "SeedMismatch"),
        (BackwardUnsupported, "BackwardUnsupported"),
        (HigherOrderUnsupported, "HigherOrderUnsupported"),
        (LockPoisoned, "LockPoisoned"),
    ] {
        let diagnostic = AutogradError {
            kind,
            op: "backward",
            dtype: DType::F32,
            reason: format!("reason for {code}").into(),
        };
        let error = Error::Autograd(diagnostic.clone());
        assert_eq!(
            error.to_string(),
            format!("{code} in backward (float32): reason for {code}")
        );
        assert!(matches!(error, Error::Autograd(inner) if inner == diagnostic));
    }
}
