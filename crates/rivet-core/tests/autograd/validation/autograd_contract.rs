//! Check the shared examples against Rivet forwards and analytic derivatives.
//! These tests do not execute a Rivet backward pass.
use rivet_core::{DType, Device, Result, Tensor};
use serde_json::{Value, json};

fn contract() -> Value {
    serde_json::from_str(include_str!("../../fixtures/autograd_contract.json")).unwrap()
}

fn vector(values: &Value, dtype: DType) -> Result<Tensor> {
    let values: Vec<f64> = serde_json::from_value(values.clone()).unwrap();
    let len = values.len();
    Tensor::from_vec(values, len, &Device::Cpu)?.to_dtype(dtype)
}

fn values(t: &Tensor) -> Result<Value> {
    assert_eq!(t.rank(), 1);
    Ok(json!(t.to_dtype(DType::F64)?.to_vec::<f64>()?))
}

#[test]
fn scalar_loss_and_leaf_snapshots() -> Result<()> {
    let cases = contract();
    let energy = &cases["energy"];
    let slots = &energy["backward"];
    for dtype in [DType::F32, DType::F64] {
        let x = vector(&cases["x"], dtype)?;
        let loss = x.square()?.sum_all()?;
        assert_eq!(loss.dtype(), dtype);
        assert_eq!(loss.rank(), 0);
        assert_eq!(json!(loss.dims()), energy["shape"]);
        assert_eq!(
            json!(loss.to_dtype(DType::F64)?.to_vec0::<f64>()?),
            energy["value"]
        );

        let dx = x.add(&x)?;
        assert_eq!(values(&dx)?, energy["grad"]);
        assert_eq!(slots.get("initial"), Some(&Value::Null));
        assert_eq!(values(&dx)?, slots["first"]);
        assert_eq!(values(&dx.add(&dx)?)?, slots["second"]);
        assert_eq!(slots.get("after_zero_grad"), Some(&Value::Null));
        assert_eq!(values(&dx)?, slots["first_snapshot_after_clear"]);

        let z = x.mul(&x)?;
        let shared = &cases["shared_subexpression"];
        assert_eq!(
            json!(
                z.add(&z)?
                    .sum_all()?
                    .to_dtype(DType::F64)?
                    .to_vec0::<f64>()?
            ),
            shared["value"]
        );
        assert_eq!(values(&dx.add(&dx)?)?, shared["grad"]);
    }
    Ok(())
}

#[test]
fn functional_examples_and_argument_identity() -> Result<()> {
    let cases = contract();
    let x = vector(&cases["x"], DType::F64)?;
    let functional = &cases["energy"]["functional"];
    let args = &cases["arguments"];
    let zeros = values(&x.zeros_like()?)?;
    let dx = values(&x.add(&x)?)?;
    assert_eq!(
        functional["caller_grad_before"],
        functional["caller_grad_after"]
    );
    assert_eq!(functional["constant_grad"], zeros);
    assert_eq!(functional["detached_grad"], zeros);
    assert_eq!(
        args["same_handle_two_positions"],
        json!([values(&x)?, values(&x)?])
    );
    assert_eq!(args["same_position_used_twice"], dx);
    assert_eq!(args["second_unused_argnums_1_0"], json!([zeros, dx]));
    Ok(())
}

#[test]
fn pullbacks_are_independent() -> Result<()> {
    let cases = contract();
    let square = &cases["square_vjp"];
    let x = vector(&cases["x"], DType::F64)?;
    assert_eq!(values(&x.square()?)?, square["value"]);
    let pullbacks = square["pullbacks"].as_array().unwrap();
    assert!(pullbacks.len() >= 2);
    for example in pullbacks {
        let seed = vector(&example["seed"], x.dtype())?;
        let dx = x.add(&x)?.mul(&seed)?;
        assert_eq!(values(&dx)?, example["grad"]);
    }
    Ok(())
}

#[test]
fn only_scalar_outputs_have_an_implicit_seed() {
    let cases = contract();
    let seeds = cases["seeds"].as_array().unwrap();
    assert!(
        seeds
            .iter()
            .any(|c| c["output"] == json!([1]) && c["seed"].is_null())
    );
    for case in seeds {
        let output = case["output"].as_array().unwrap();
        let valid = match case.get("seed").unwrap() {
            Value::Null => output.is_empty(),
            shape => {
                shape.as_array().unwrap() == output
                    && case.get("seed_dtype").is_none_or(|v| v == "float32")
                    && case.get("seed_device").is_none_or(|v| v == "cpu")
            }
        };
        let error = (!valid).then_some("SeedMismatch");
        assert_eq!(case.get("error"), Some(&json!(error)), "{case}");
    }
}

#[cfg(feature = "autograd")]
#[test]
fn expected_errors_match_rust_categories() {
    use rivet_core::autograd::AutogradErrorKind::*;
    let examples = contract();
    for (case, kind) in [
        ("untracked_backward", NoGraph),
        ("integer_require_grad", InvalidLeaf),
        ("non_leaf_require_grad", InvalidLeaf),
        ("unimplemented_op", BackwardUnsupported),
        ("escaped_pullback", HigherOrderUnsupported),
        ("poisoned_slot", LockPoisoned),
    ] {
        assert_eq!(examples["errors"][case], kind.name());
    }
    for seed in examples["seeds"].as_array().unwrap() {
        if !seed["error"].is_null() {
            assert_eq!(seed["error"], SeedMismatch.name());
        }
    }
}
