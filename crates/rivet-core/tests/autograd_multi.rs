#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{Argnums, AutogradErrorKind, TransformError, grad_wrt, no_grad, value_and_grad_wrt},
};
use serde_json::{Value, json};
use std::cell::Cell;

const CPU: Device = Device::Cpu;

fn values(grads: &[Tensor]) -> Result<Value> {
    let values = grads
        .iter()
        .map(|g| g.to_vec::<f64>())
        .collect::<Result<Vec<_>>>()?;
    Ok(json!(values))
}

#[test]
fn positions_distinguish_aliases_and_return_in_requested_order() -> Result<()> {
    let spec: Value =
        serde_json::from_str(include_str!("fixtures/autograd_contract.json")).unwrap();
    let x = Tensor::from_vec(
        serde_json::from_value::<Vec<f64>>(spec["x"].clone()).unwrap(),
        2,
        &CPU,
    )?
    .require_grad()?;
    x.sum_all()?.backward()?;
    let old = x.grad()?.unwrap();
    let args = [x.clone(), x.clone()];
    let expected = &spec["arguments"];
    let calls = Cell::new(0);
    let evaluate = value_and_grad_wrt(
        |xs| {
            calls.set(calls.get() + 1);
            assert!(xs[0].same_storage(&xs[1]));
            assert_ne!(xs[0].id(), xs[1].id());
            assert!(xs.iter().all(Tensor::is_leaf));
            xs[0].mul(&xs[1])?.sum_all()
        },
        [0, 1],
    )?;
    for count in 1..=2 {
        let (value, grads) = no_grad(|| evaluate(&args))?;
        assert_eq!(calls.get(), count);
        assert_eq!(value.to_scalar::<f64>()?, 13.);
        assert_eq!(values(&grads)?, expected["same_handle_two_positions"]);
    }
    let derivative = grad_wrt(|xs| xs[0].square()?.sum_all(), [1, 0])?;
    assert_eq!(
        values(&derivative(&args)?)?,
        expected["second_unused_argnums_1_0"]
    );
    let partial = grad_wrt(
        |xs| {
            assert!(xs[0].is_leaf() && !xs[1].requires_grad());
            xs[0].mul(&xs[1])?.sum_all()
        },
        [0],
    )?;
    assert_eq!(partial(&args)?[0].to_vec::<f64>()?, [2., -3.]);
    assert_eq!(x.grad()?.unwrap().id(), old.id());
    Ok(())
}

#[test]
fn shared_branch_and_unused_positions_preserve_per_argument_metadata() -> Result<()> {
    let f = grad_wrt(
        |xs| {
            let z = xs[0].mul(&xs[2])?;
            z.add(&z)?.sum_all()
        },
        [2, 1, 0],
    )?;
    let a = Tensor::from_slice(&[1f32, 2.], 2, &CPU)?;
    let b = Tensor::zeros([0, 3], DType::F64, &CPU)?;
    let c = Tensor::from_slice(&[-1f32, 3.], 2, &CPU)?;
    let grads = f(&[a, b, c])?;
    assert_eq!(grads[0].to_vec::<f32>()?, [2., 4.]);
    assert_eq!(grads[1].shape().dims(), [0, 3]);
    assert_eq!(grads[1].dtype(), DType::F64);
    assert_eq!(grads[2].to_vec::<f32>()?, [-2., 6.]);
    Ok(())
}

#[test]
fn validate_positions_before_invoking_the_callback() -> Result<()> {
    let f = |_: &[Tensor]| -> Result<Tensor> { panic!("must not run") };
    assert!(grad_wrt(f, []).is_err());
    assert!(value_and_grad_wrt(f, [1, 0, 1]).is_err());
    let bad = grad_wrt(f, [1])?;
    assert!(bad(&[]).is_err());
    assert!(bad(&[Tensor::full(1f32, (), &CPU)?]).is_err());
    let integer = Tensor::full(1i32, (), &CPU)?;
    assert!(
        matches!(grad_wrt(f,[0])?(&[integer]),Err(Error::Autograd(err)) if err.kind == AutogradErrorKind::InvalidLeaf)
    );
    Ok(())
}

#[test]
fn callback_errors_and_nested_transforms_leave_the_input_unchanged() -> Result<()> {
    let x = Tensor::full(2f32, (), &CPU)?.require_grad()?;
    let selected = Argnums::new([1])?;
    let bad = selected.try_value_and_grad(vec![None, Some(x.clone())], |_| Err("callback"));
    assert!(matches!(bad, Err(TransformError::Callback("callback"))));
    let good = grad_wrt(|xs| xs[0].square(), [0])?;
    let nested = grad_wrt(|xs| Ok(good(xs)?.remove(0)), [0])?;
    assert!(
        matches!(nested(std::slice::from_ref(&x)),Err(Error::Autograd(err)) if err.kind == AutogradErrorKind::HigherOrderUnsupported)
    );
    assert_eq!(good(std::slice::from_ref(&x))?[0].to_scalar::<f32>()?, 4.);
    assert!(x.grad()?.is_none());
    Ok(())
}
