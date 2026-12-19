//! Only the versioned Rivet entry point reserves a status result.

use rivet_pjrt::{CHECKED_MODULE, Error, PjrtClient, Result, RuntimeCheck};

#[test]
fn checked_dispatch_hides_only_the_last_scalar() -> Result<()> {
    let client = PjrtClient::cpu()?;
    let module = r#"module {
        func.func @main(%x: tensor<i32>) -> (tensor<i32>, tensor<i32>) {
            return %x, %x : tensor<i32>, tensor<i32>
        }
    }"#;
    let ordinary = client.compile_stablehlo(module)?;
    let checked = client.compile_stablehlo(&module.replacen("module {", CHECKED_MODULE, 1))?;
    assert!(!ordinary.has_runtime_checks());
    assert_eq!(ordinary.outputs().len(), 2);
    assert!(checked.has_runtime_checks());
    assert_eq!(checked.outputs(), &ordinary.outputs()[..1]);
    let run = |code: i32| {
        let arg = client.put_bytes(&code.to_ne_bytes(), checked.inputs()[0].clone())?;
        checked.run_buffers(&[arg])
    };
    for (code, expected) in [
        (1, RuntimeCheck::DivisionByZero),
        (2, RuntimeCheck::RoundingOverflow),
        (3, RuntimeCheck::NegativeExponent),
        (4, RuntimeCheck::ExponentOutOfRange),
        (5, RuntimeCheck::ZeroDiagonal),
        (6, RuntimeCheck::NotPositiveDefinite),
        (7, RuntimeCheck::InvalidIndex),
        (8, RuntimeCheck::SingularPivot),
        (9, RuntimeCheck::InvalidScale),
        (10, RuntimeCheck::InvalidZeroPoint),
        (11, RuntimeCheck::NonfiniteQuantization),
        (12, RuntimeCheck::InvalidWeight),
        (13, RuntimeCheck::InsufficientWeight),
        (14, RuntimeCheck::InvalidClass),
        (15, RuntimeCheck::NegativeLength),
        (16, RuntimeCheck::ExcessLength),
        (17, RuntimeCheck::InvalidBins),
        (18, RuntimeCheck::InvalidEdges),
        (19, RuntimeCheck::DynamicShape),
        (20, RuntimeCheck::LoopLimit),
    ] {
        assert_eq!(expected as i32, code);
        assert!(matches!(run(code), Err(Error::Check(err)) if err == expected));
    }
    assert!(matches!(run(99), Err(Error::Output(_))));
    assert_eq!(run(0)?[0].to_bytes()?, 0i32.to_ne_bytes());
    let invalid = module
        .replacen("module {", CHECKED_MODULE, 1)
        .replace("i32", "i64");
    assert!(matches!(
        client.compile_stablehlo(&invalid),
        Err(Error::Signature(_))
    ));
    Ok(())
}
