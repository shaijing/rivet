#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{dynamic_fori_loop, grad, grad_wrt, is_grad_enabled, jvp, vjp, while_loop},
};
use std::cell::Cell;

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}

#[test]
fn integer_bounds_and_reusable_pullback() -> Result<()> {
    let x = scalar(1.)?;
    let upper = Tensor::full(5i32, (), &Device::Cpu)?;
    let calls = Cell::new(0);
    let f = |t: &Tensor| {
        dynamic_fori_loop(
            0,
            &upper,
            |i, c| {
                calls.set(calls.get() + 1);
                c.mul_scalar(2f64)?.add_scalar(i as f64)
            },
            t,
            5,
        )
    };
    let (y, dy) = jvp(f, &x, &scalar(2.)?)?;
    assert_eq!(y.to_scalar::<f64>()?, 58.);
    assert_eq!(dy.to_scalar::<f64>()?, 64.);
    let (_, pull) = vjp(f, &x)?;
    for w in [1., -3., 0.] {
        assert_eq!(pull.apply(&scalar(w)?)?.to_scalar::<f64>()?, 32. * w);
    }
    assert_eq!(calls.get(), 10);
    assert_eq!(
        dynamic_fori_loop(3, -1, |_, _| unreachable!(), &x, 0)?.id(),
        x.id()
    );
    assert!(dynamic_fori_loop(i64::MIN, i64::MAX, |_, _| unreachable!(), &x, 5).is_err());
    assert!(dynamic_fori_loop(0, &x, |_, _| unreachable!(), &x, 5).is_err());
    assert!(dynamic_fori_loop(0, 1, |_, c| c.unsqueeze(0), &x, 1).is_err());
    Ok(())
}

#[test]
fn condition_only_selects_the_path_and_outer_derivatives_see_the_body() -> Result<()> {
    let params = [scalar(1.)?, scalar(2.)?];
    let model = |args: &[Tensor]| {
        while_loop(
            |t| {
                assert!(!is_grad_enabled() && !t.requires_grad());
                Ok(t.to_scalar::<f64>()? < 5.)
            },
            |t| t.mul(&args[1]),
            &args[0],
            3,
        )
    };
    // Around the evaluation point the loop executes three times, x*s³.
    let slopes = grad_wrt(model, [0, 1])?;
    let g = slopes(&params)?;
    assert_eq!(g[0].to_scalar::<f64>()?, 8.);
    assert_eq!(g[1].to_scalar::<f64>()?, 12.);
    let mixed = grad_wrt(|args| Ok(slopes(args)?.remove(0)), [1])?(&params)?;
    assert_eq!(mixed[0].to_scalar::<f64>()?, 12.);
    let none = grad(|x| while_loop(|_| Ok(false), |_| unreachable!(), x, 0))(&params[0])?;
    assert_eq!(none.to_scalar::<f64>()?, 1.);
    Ok(())
}

#[test]
fn exhausted_budget_shape_and_callback_failures_restore_recording() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let calls = Cell::new(0);
    let failed = while_loop(
        |_| Ok(true),
        |t| {
            calls.set(calls.get() + 1);
            t.square()
        },
        &x,
        2,
    );
    assert!(
        matches!(failed,Err(Error::InvalidArgument{op:"while_loop",reason}) if reason.contains("max_steps"))
    );
    assert_eq!(calls.get(), 2);
    assert!(while_loop(|_| Ok(true), |t| t.detach().to_dtype(DType::F32), &x, 1).is_err());
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        while_loop(|_| panic!("predicate"), |_| unreachable!(), &x, 0)
    }));
    assert!(panic.is_err() && is_grad_enabled());
    assert!(x.grad()?.is_none());
    x.square()?.backward()?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 4.);
    Ok(())
}
