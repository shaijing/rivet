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
    assert!(matches!(
        run(1),
        Err(Error::Check(RuntimeCheck::DivisionByZero))
    ));
    assert!(matches!(
        run(2),
        Err(Error::Check(RuntimeCheck::RoundingOverflow))
    ));
    assert!(matches!(
        run(3),
        Err(Error::Check(RuntimeCheck::NegativeExponent))
    ));
    assert!(matches!(
        run(4),
        Err(Error::Check(RuntimeCheck::ExponentOutOfRange))
    ));
    assert!(matches!(
        run(5),
        Err(Error::Check(RuntimeCheck::ZeroDiagonal))
    ));
    assert!(matches!(
        run(6),
        Err(Error::Check(RuntimeCheck::NotPositiveDefinite))
    ));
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
