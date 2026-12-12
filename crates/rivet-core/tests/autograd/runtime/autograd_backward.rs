#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, no_grad},
};
use serde_json::Value;

const CPU: Device = Device::Cpu;

fn grad(tensor: &Tensor) -> Result<Tensor> {
    let value = tensor.grad()?.expect("leaf should have a gradient");
    assert!(!value.requires_grad());
    Ok(value)
}

fn check_error(result: Result<()>, expected: AutogradErrorKind) {
    let Err(Error::Autograd(error)) = result else {
        panic!("expected {expected:?}, got {result:?}")
    };
    assert_eq!(error.kind, expected);
    assert_eq!(error.op, "backward");
}

#[test]
fn repeated_backward_matches_shared_contract_and_preserves_snapshots() -> Result<()> {
    let cases: Value =
        serde_json::from_str(include_str!("../../fixtures/autograd_contract.json")).unwrap();
    let slots = &cases["energy"]["backward"];
    let expected = |field: &Value| serde_json::from_value::<Vec<f64>>(field.clone()).unwrap();
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_vec(expected(&cases["x"]), 2, &CPU)?
            .to_dtype(dtype)?
            .require_grad()?;
        let loss = x.square()?.sum_all()?;
        assert!(x.grad()?.is_none());
        rivet_core::autograd::backward_retain(&loss, None)?;
        let first = grad(&x)?;
        assert_eq!(first.dtype(), dtype);
        assert_eq!(
            first.to_dtype(DType::F64)?.to_vec::<f64>()?,
            expected(&slots["first"])
        );
        no_grad(|| loss.backward())?;
        assert_eq!(
            grad(&x)?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            expected(&slots["second"])
        );
        assert!(loss.grad()?.is_none());
        x.zero_grad()?;
        assert!(x.grad()?.is_none());
        assert_eq!(
            first.to_dtype(DType::F64)?.to_vec::<f64>()?,
            expected(&slots["first_snapshot_after_clear"])
        );
        let z = x.mul(&x)?;
        z.add(&z)?.sum_all()?.backward()?;
        assert_eq!(
            grad(&x)?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            expected(&cases["shared_subexpression"]["grad"])
        );
        assert!(z.grad()?.is_none());
    }
    Ok(())
}

#[test]
fn validate_seed_before_any_leaf_commit() -> Result<()> {
    let x = Tensor::full(2f32, 1, &CPU)?.require_grad()?;
    let y = Tensor::full(3f32, 1, &CPU)?.require_grad()?;
    let z = x.mul(&y)?;
    check_error(z.detach().backward(), AutogradErrorKind::NoGraph);
    check_error(z.backward(), AutogradErrorKind::SeedMismatch);
    rivet_core::autograd::backward_retain(&z, Some(&Tensor::full(2f32, 1, &CPU)?))?;
    for bad in [
        Tensor::full(1f32, (), &CPU)?,
        Tensor::full(1f32, [1, 1], &CPU)?,
        Tensor::full(1f32, 2, &CPU)?,
        Tensor::full(1f64, 1, &CPU)?,
    ] {
        check_error(z.backward_with(&bad), AutogradErrorKind::SeedMismatch);
        assert_eq!(grad(&x)?.to_vec::<f32>()?, [6.]);
        assert_eq!(grad(&y)?.to_vec::<f32>()?, [4.]);
    }
    x.sum_all()?.backward()?;
    assert_eq!(grad(&x)?.to_vec::<f32>()?, [7.]);
    assert_eq!(grad(&y)?.to_vec::<f32>()?, [4.]);
    Ok(())
}

#[test]
fn leaf_seed_is_detached_and_strided() -> Result<()> {
    let x = Tensor::zeros([2, 3], DType::F64, &CPU)?.require_grad()?;
    let seed = Tensor::arange(0f64, 6., &CPU)?
        .reshape([3, 2])?
        .transpose(0, 1)?
        .require_grad()?;
    rivet_core::autograd::backward_retain(&x, Some(&seed))?;
    assert!(seed.grad()?.is_none());
    assert_eq!(grad(&x)?.to_vec::<f64>()?, [0., 2., 4., 1., 3., 5.]);
    x.backward_with(&x)?;
    assert_eq!(grad(&x)?.to_vec::<f64>()?, [0., 2., 4., 1., 3., 5.]);
    Ok(())
}

#[test]
fn reversed_leaf_orders_and_shared_roots_accumulate_concurrently() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?.require_grad()?;
    let y = Tensor::full(3f64, (), &CPU)?.require_grad()?;
    let a = x.mul(&y)?;
    let b = y.mul(&x)?;
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        let jobs = [&a, &b, &a, &b].map(|root| {
            let barrier = &barrier;
            scope.spawn(move || -> Result<()> {
                barrier.wait();
                for _ in 0..100 {
                    rivet_core::autograd::backward_retain(root, None)?;
                }
                Ok(())
            })
        });
        for job in jobs {
            job.join().expect("backward thread")?;
        }
        Ok::<_, Error>(())
    })?;
    assert_eq!(grad(&x)?.to_scalar::<f64>()?, 1200.);
    assert_eq!(grad(&y)?.to_scalar::<f64>()?, 800.);
    Ok(())
}

#[test]
fn deep_chain_keeps_the_reverse_stack_bounded() -> Result<()> {
    let x = Tensor::full(1f32, (), &CPU)?.require_grad()?;
    let mut out = x.clone();
    for _ in 0..20_000 {
        out = out.add(&x)?;
    }
    out.backward()?;
    assert_eq!(grad(&x)?.to_scalar::<f32>()?, 20_001.);
    Ok(())
}
