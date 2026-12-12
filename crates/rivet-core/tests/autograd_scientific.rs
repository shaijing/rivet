#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{OdeOptions, OdeStrategy, SolveOptions, implicit_ridge, ode_solve, vjp_many},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

const CPU: Device = Device::Cpu;

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}

fn close(t: &Tensor, expected: &[f64], tolerance: f64) -> Result<()> {
    let actual = t.to_vec::<f64>()?;
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < tolerance, "{actual:?} vs {expected:?}");
    }
    Ok(())
}

#[test]
fn exponential_adjoint_replays_only_accepted_half_steps() -> Result<()> {
    for strategy in [OdeStrategy::Unroll, OdeStrategy::Adjoint] {
        let calls = Arc::new(AtomicUsize::new(0));
        let accepted = AtomicUsize::new(0);
        let forward = AtomicUsize::new(0);
        let solve = |args: &[Tensor]| {
            let count = calls.clone();
            let result = ode_solve(
                move |_, y, params| {
                    count.fetch_add(1, Relaxed);
                    y.mul(&params[0])
                },
                &args[0],
                0.,
                1.,
                &args[1..],
                OdeOptions {
                    strategy,
                    initial_steps: 1,
                    checkpoint_interval: 3,
                    rtol: 1e-9,
                    atol: 1e-11,
                    ..Default::default()
                },
            )?;
            assert!(result.rejected_steps > 0);
            assert_eq!(
                result.evaluations,
                12 * (result.accepted_steps + result.rejected_steps)
            );
            assert_eq!(
                result.checkpoints,
                match strategy {
                    OdeStrategy::Unroll => 0,
                    OdeStrategy::Adjoint => result.accepted_steps.div_ceil(3),
                }
            );
            forward.store(result.evaluations, Relaxed);
            accepted.store(result.accepted_steps, Relaxed);
            Ok(vec![result.value])
        };
        let (values, pullback) = vjp_many(solve, &[scalar(1.5)?, scalar(2.)?])?;
        let exact = 2f64.exp();
        close(&values[0], &[1.5 * exact], 1e-6)?;
        assert_eq!(calls.load(Relaxed), forward.load(Relaxed));
        for i in 1..=2 {
            let derivatives = pullback.apply(&[scalar(1.)?])?;
            close(&derivatives[0], &[exact], 1e-6)?;
            close(&derivatives[1], &[1.5 * exact], 1e-6)?;
            let replay = match strategy {
                OdeStrategy::Unroll => 0,
                OdeStrategy::Adjoint => 8 * accepted.load(Relaxed),
            };
            assert_eq!(calls.load(Relaxed), forward.load(Relaxed) + i * replay);
        }
    }
    Ok(())
}

#[test]
fn time_dependent_reverse_integration_and_limits() -> Result<()> {
    let integrate = |end, max_steps| {
        ode_solve(
            |t, y, _| y.ones_like()?.mul_scalar(t),
            &scalar(3.)?,
            2.,
            end,
            &[],
            OdeOptions {
                max_steps,
                ..Default::default()
            },
        )
    };
    close(&integrate(0., 10)?.value, &[1.], 1e-12)?;
    assert_eq!(integrate(2., 1)?.evaluations, 0);
    assert!(integrate(0., 1).is_err());
    assert!(integrate(f64::NAN, 10).is_err());
    Ok(())
}

#[test]
fn ridge_differentiates_all_operands_and_reports_nonconvergence() -> Result<()> {
    let a = Tensor::from_slice(&[1f64, 0., 0., 2.], [2, 2], &CPU)?;
    let b = Tensor::from_slice(&[2f64, 5.], 2, &CPU)?;
    let lambda = scalar(1.)?;
    let tolerance = SolveOptions {
        rtol: 1e-11,
        atol: 1e-12,
    };
    assert!(implicit_ridge(&a, &b, &lambda, 1, tolerance).is_err());
    assert!(implicit_ridge(&a, &b, &scalar(0.)?, 10, tolerance).is_err());
    let (values, pullback) = vjp_many(
        |args| {
            Ok(vec![implicit_ridge(
                &args[0], &args[1], &args[2], 10, tolerance,
            )?])
        },
        &[a, b.clone(), lambda],
    )?;
    close(&values[0], &[1., 2.], 1e-10)?;
    let gradients = pullback.apply(&[b])?;
    close(&gradients[0], &[0., -1., -1., -3.], 1e-10)?;
    close(&gradients[1], &[1., 2.], 1e-10)?;
    close(&gradients[2], &[-3.], 1e-10)
}
