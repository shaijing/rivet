#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, Pullback, TransformError, grad, is_grad_enabled, no_grad, try_vjp,
        value_and_grad, vjp,
    },
};
use serde_json::Value;
use std::{cell::Cell, thread};

const CPU: Device = Device::Cpu;

fn energy(x: &Tensor) -> Result<Tensor> {
    x.square()?.sum_all()
}

fn expect_kind<T>(result: Result<T>, kind: AutogradErrorKind) {
    let Err(Error::Autograd(err)) = result else {
        panic!("expected {kind:?}")
    };
    assert_eq!(err.kind, kind);
}

fn vector(data: &Value) -> Result<Tensor> {
    let data: Vec<f64> = serde_json::from_value(data.clone()).unwrap();
    Tensor::from_slice(&data, data.len(), &CPU)
}

#[test]
fn shared_contract_and_borrowed_closures() -> Result<()> {
    let cases: Value =
        serde_json::from_str(include_str!("../../fixtures/autograd_contract.json")).unwrap();
    let spec = &cases["energy"];
    let x = vector(&cases["x"])?.require_grad()?;
    x.backward_with(&vector(&spec["functional"]["caller_grad_before"])?)?;
    let old = x.grad()?.unwrap();
    let calls = Cell::new(0);
    let f = |t: &Tensor| {
        calls.set(calls.get() + 1);
        assert!(t.is_leaf() && t.requires_grad() && t.same_storage(&x));
        assert_ne!(t.id(), x.id());
        energy(t)
    };
    let derivative = grad(f);
    for _ in 0..2 {
        let dx = derivative(&x)?;
        assert!(!dx.requires_grad());
        assert_eq!(dx.to_vec::<f64>()?, vector(&spec["grad"])?.to_vec::<f64>()?);
    }
    let (value, dx) = value_and_grad(f)(&x)?;
    assert_eq!(calls.get(), 3);
    assert!(!value.requires_grad() && !dx.requires_grad());
    assert_eq!(value.to_scalar::<f64>()?, spec["value"].as_f64().unwrap());
    assert_eq!(dx.to_vec::<f64>()?, [4., -6.]);
    // A captured alias has a separate identity from the formal input.
    assert_eq!(
        grad(|t| t.mul(&x)?.sum_all())(&x)?.to_vec::<f64>()?,
        [2., -3.]
    );
    assert_eq!(grad(|_| energy(&x))(&x)?.to_vec::<f64>()?, [0., 0.]);
    assert_eq!(
        grad(|t| energy(&t.detach()))(&x)?.to_vec::<f64>()?,
        [0., 0.]
    );
    assert_eq!(x.grad()?.unwrap().id(), old.id());

    let spec = &cases["square_vjp"];
    let (value, pb) = vjp(
        |t| {
            calls.set(calls.get() + 1);
            t.square()
        },
        &x,
    )?;
    assert_eq!(value.to_vec::<f64>()?, [4., 9.]);
    expect_kind(pb.apply_scalar(), AutogradErrorKind::SeedMismatch);
    for item in spec["pullbacks"].as_array().unwrap() {
        let seed = vector(&item["seed"])?.require_grad()?;
        let dx = pb.apply(&seed)?;
        assert!(!dx.requires_grad());
        assert_eq!(dx.to_vec::<f64>()?, vector(&item["grad"])?.to_vec::<f64>()?);
        assert!(seed.grad()?.is_none());
    }
    assert_eq!(calls.get(), 4);
    assert_eq!(x.grad()?.unwrap().id(), old.id());
    Ok(())
}

#[test]
fn constant_and_disconnected_outputs_validate_metadata() -> Result<()> {
    let x = Tensor::zeros([0, 2], DType::F32, &CPU)?;
    let (_, pb) = vjp(|_| Tensor::full(9f64, 3, &CPU), &x)?;
    expect_kind(
        pb.apply(&Tensor::full(1f32, 3, &CPU)?),
        AutogradErrorKind::SeedMismatch,
    );
    expect_kind(pb.apply_scalar(), AutogradErrorKind::SeedMismatch);
    let dx = pb.apply(&Tensor::full(1f64, 3, &CPU)?)?;
    assert_eq!(dx.dtype(), x.dtype());
    assert_eq!(dx.shape(), x.shape());
    expect_kind(
        grad(|t| t.sum_all())(&Tensor::ones(2, DType::I32, &CPU)?),
        AutogradErrorKind::InvalidLeaf,
    );
    expect_kind(
        grad(|t| t.to_mask())(&x),
        AutogradErrorKind::BackwardUnsupported,
    );

    let captured = Tensor::full(2f32, (), &CPU)?.require_grad()?;
    let weak = captured.weak_storage();
    let (_, constant) = vjp(move |_| captured.square(), &x)?;
    assert!(weak.upgrade().is_none());
    assert_eq!(constant.apply_scalar()?.shape(), x.shape());
    Ok(())
}

#[test]
fn pullback_outlives_inputs_and_owns_only_required_snapshots() -> Result<()> {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Pullback>();
    let (input, output, pb) = {
        let x = Tensor::full(3f64, 2, &CPU)?;
        let (y, pb) = vjp(energy, &x)?;
        (x.weak_storage(), y.weak_storage(), pb)
    };
    assert!(output.upgrade().is_none());
    assert!(input.upgrade().is_some());
    thread::scope(|s| {
        for i in 1..=4 {
            let pb = &pb;
            s.spawn(move || {
                let seed = Tensor::full(f64::from(i), (), &CPU).unwrap();
                let dx = pb.apply(&seed).unwrap();
                assert_eq!(dx.to_vec::<f64>().unwrap(), [6. * f64::from(i); 2]);
            });
        }
    });
    drop(pb);
    assert!(input.upgrade().is_none());
    Ok(())
}

#[test]
fn failed_callbacks_and_unwinding_restore_both_modes() -> Result<()> {
    let x = Tensor::full(2f32, (), &CPU)?;
    no_grad(|| -> Result<()> {
        let result = try_vjp(|_| Err("callback"), &x);
        assert!(matches!(result, Err(TransformError::Callback("callback"))));
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = vjp(|_| panic!("unexpected callback exit"), &x);
        }));
        assert!(panic.is_err());
        assert!(!is_grad_enabled());
        assert_eq!(grad(energy)(&x)?.to_scalar::<f32>()?, 4.);
        assert_eq!(grad(|t| no_grad(|| energy(t)))(&x)?.to_scalar::<f32>()?, 0.);
        assert!(!is_grad_enabled());
        Ok(())
    })?;
    assert!(is_grad_enabled());
    Ok(())
}

#[test]
fn reject_nested_and_escaped_transforms_without_publishing_gradients() -> Result<()> {
    let x = Tensor::full(2f32, (), &CPU)?.require_grad()?;
    let higher = AutogradErrorKind::HigherOrderUnsupported;
    assert_eq!(grad(grad(energy))(&x)?.to_scalar::<f32>()?, 2.);
    assert_eq!(grad(grad(grad(energy)))(&x)?.to_scalar::<f32>()?, 0.);
    expect_kind(
        grad(|t| {
            x.backward()?;
            energy(t)
        })(&x),
        higher,
    );
    let (_, pb) = vjp(energy, &x)?;
    expect_kind(grad(|_| pb.apply_scalar())(&x), higher);
    let mut escaped = None;
    let _ = vjp(
        |t| {
            let y = t.square()?.add(&x)?;
            thread::scope(|s| {
                s.spawn(|| expect_kind(grad(energy)(&y), higher))
                    .join()
                    .unwrap()
            });
            escaped = Some(y);
            energy(t)
        },
        &x,
    )?;
    let escaped = escaped.unwrap();
    expect_kind(escaped.backward(), higher);
    expect_kind(grad(energy)(&escaped), higher);
    assert!(x.grad()?.is_none());
    assert_eq!(grad(energy)(&x)?.to_scalar::<f32>()?, 4.);
    Ok(())
}
