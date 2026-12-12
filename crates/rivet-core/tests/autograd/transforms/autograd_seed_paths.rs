#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, TensorSpec, Tree, linearize, linearize_tree, vjp, vjp_tree},
};

fn tree(x: Tensor, y: Tensor) -> Tree {
    Tree::Map(vec![(
        "weights".into(),
        Tree::List(vec![Tree::Leaf(x), Tree::Leaf(y)]),
    )])
}

fn check(result: Result<Tree>) {
    let Error::Autograd(err) = result.unwrap_err() else {
        panic!("expected a seed diagnostic")
    };
    assert_eq!(err.kind, AutogradErrorKind::SeedMismatch);
    assert!(err.reason.contains(r#"$["weights"][1]"#), "{err}");
    assert!(err.reason.contains("expected") && err.reason.contains("got"));
}

#[test]
fn failed_direction_and_seed_identify_the_same_path() -> Result<()> {
    let scalar = Tensor::ones((), DType::F64, &Device::Cpu)?;
    let vector = Tensor::ones(2, DType::F64, &Device::Cpu)?;
    let valid = tree(scalar.clone(), vector.clone());
    let wrong = tree(scalar.clone(), scalar.clone());
    let (_, push) = linearize_tree(|t| Ok(t.clone()), valid.clone())?;
    let (_, pull) = vjp_tree(|t| Ok(t.clone()), valid.clone())?;
    check(push.apply(&wrong));
    check(push.apply_with_stats(&wrong).map(|(t, _)| t));
    check(push.transpose(&wrong));
    check(pull.apply(&wrong));
    check(pull.apply_batched(
        &tree(
            vector.clone(),
            Tensor::ones((3, 2), DType::F64, &Device::Cpu)?,
        ),
        1,
    ));
    push.apply(&valid)?;
    pull.apply(&valid)?;
    let (_, p) = linearize(Tensor::square, &scalar)?;
    let (_, q) = vjp(Tensor::square, &scalar)?;
    assert_eq!(p.input_specs(), [TensorSpec::of(&scalar)]);
    assert_eq!(p.output_specs(), q.seed_specs());
    Ok(())
}
