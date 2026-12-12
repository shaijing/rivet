#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{LossScaleState, LossScaler, grad, is_grad_enabled},
};
const CPU: Device = Device::Cpu;

#[test]
fn scale_is_differentiable_and_microbatches_share_one_factor() -> Result<()> {
    let x = Tensor::full(3f32, (), &CPU)?.require_grad()?;
    let mut scaler = LossScaler::dynamic(8., 2., 0.5, 2)?;
    for _ in 0..3 {
        scaler.scale(&x.square()?)?.backward()?;
    }
    let snapshot = x.grad()?.unwrap();
    assert_eq!(snapshot.to_scalar::<f32>()?, 144.);
    assert!(scaler.step(std::slice::from_ref(&snapshot), |g| {
        assert!(!is_grad_enabled() && !g[0].requires_grad());
        assert_eq!(g[0].to_scalar::<f32>()?, 18.);
        Ok(())
    })?);
    assert_eq!(x.grad()?.unwrap().to_scalar::<f32>()?, 144.);
    x.zero_grad()?;
    assert_eq!(scaler.state().growth_tracker, 1);
    assert!(scaler.step(&[snapshot], |_| Ok(()))?);
    assert_eq!(scaler.get_scale(), 16.);
    assert_eq!(scaler.state().growth_tracker, 0);
    let df = grad(|t| scaler.scale(&t.square()?));
    assert_eq!(df(&x)?.to_scalar::<f32>()?, 96.);
    assert_eq!(grad(df)(&x)?.to_scalar::<f32>()?, 32.);
    Ok(())
}

#[test]
fn nonfinite_inputs_and_overflow_after_division_skip_the_whole_update() -> Result<()> {
    let small = Tensor::full(2f32, (), &CPU)?;
    let mut scaler = LossScaler::dynamic(1., 2., 0.5, 2)?;
    assert!(scaler.step(std::slice::from_ref(&small), |_| Ok(()))?);
    for (value, expected) in [
        (f32::NAN, 0.5),
        (f32::MAX, 0.25),
        (f32::NEG_INFINITY, 0.125),
    ] {
        let bad = Tensor::full(value, (), &CPU)?;
        if value.is_finite() {
            assert!(LossScaler::all_finite(std::slice::from_ref(&bad))?);
            assert!(!LossScaler::all_finite(&[scaler.unscale(&bad)?])?);
        }
        assert!(!scaler.step(&[small.clone(), bad], |_| panic!("must skip"))?);
        assert_eq!(scaler.get_scale(), expected);
        assert_eq!(scaler.state().growth_tracker, 0);
    }
    let mut fixed = LossScaler::fixed(512.)?;
    assert!(
        !fixed.step(&[Tensor::full(f64::INFINITY, (), &CPU)?], |_| panic!(
            "must skip"
        ))?
    );
    assert_eq!(fixed.get_scale(), 512.);
    Ok(())
}

#[test]
fn extreme_and_strided_values_round_once_and_preserve_signed_zero() -> Result<()> {
    let tiny = f64::from_bits(1);
    let s = LossScaler::fixed(tiny)?;
    let x = Tensor::from_slice(
        &[tiny, f64::NAN, -tiny, f64::INFINITY, -0., 0.],
        [3, 2],
        &CPU,
    )?;
    let column = x.get_on_dim(1, 0)?;
    assert!(!LossScaler::all_finite(&[x])?);
    assert!(LossScaler::all_finite(std::slice::from_ref(&column))?);
    let values = s.unscale(&column)?.to_vec::<f64>()?;
    assert_eq!(values, [1., -1., 0.]);
    assert!(values[2].is_sign_negative());
    assert!(LossScaler::all_finite(&[Tensor::zeros(
        [2, 0],
        DType::F32,
        &CPU
    )?])?);
    let mut max = LossScaler::dynamic(f64::MAX, 2., 0.5, 1)?;
    assert!(max.step(&[Tensor::full(f64::MAX, (), &CPU)?], |v| {
        assert_eq!(v[0].to_scalar::<f64>()?, 1.);
        Ok(())
    })?);
    assert_eq!(max.get_scale(), f64::MAX);
    Ok(())
}

#[test]
fn state_restoration_and_callback_failure_are_transactional() -> Result<()> {
    let mut s = LossScaler::default();
    let finite = Tensor::full(4f64, (), &CPU)?;
    assert!(s.step(std::slice::from_ref(&finite), |_| Ok(()))?);
    let state = s.state();
    let mut restored = LossScaler::from_state(state)?;
    assert!(
        s.step(std::slice::from_ref(&finite), |_| Err(
            Error::EmptyTensorList
        ))
        .is_err()
    );
    assert_eq!(state, s.state());
    assert!(is_grad_enabled());
    for bad in [
        LossScaleState { scale: 0., ..state },
        LossScaleState {
            scale: f64::INFINITY,
            ..state
        },
        LossScaleState {
            growth_tracker: state.growth_interval,
            ..state
        },
        LossScaleState {
            dynamic: false,
            ..state
        },
        LossScaleState {
            growth_factor: 1.,
            ..state
        },
        LossScaleState {
            backoff_factor: 1.,
            ..state
        },
        LossScaleState {
            growth_interval: 0,
            ..state
        },
    ] {
        assert!(restored.load_state(bad).is_err());
        assert_eq!(restored.state(), state);
    }
    assert!(restored.step(&[], |_| panic!("no gradients")).is_err());
    let integer = Tensor::full(3i32, (), &CPU)?;
    assert!(
        restored
            .step(&[Tensor::full(f64::NAN, (), &CPU)?, integer], |_| panic!(
                "invalid batch"
            ))
            .is_err()
    );
    assert_eq!(restored.state(), state);
    let mut invalid = LossScaler::dynamic(1e-300, 2., 0.5, 1)?;
    let x = Tensor::full(1f32, (), &CPU)?;
    assert!(invalid.scale(&x).is_err());
    assert!(
        invalid
            .step(&[x], |_| panic!("unrepresentable scale"))
            .is_err()
    );
    assert_eq!(invalid.get_scale(), 1e-300);
    Ok(())
}

#[test]
fn rounding_at_float32_limits_never_reverses_the_scale_policy() -> Result<()> {
    let low = 0.75 * f64::from(f32::from_bits(1));
    let high = f64::from(f32::MAX) * (1. + 1e-9);
    let mut s = LossScaler::dynamic(low, 2., 0.5, 1)?;
    assert!(
        !s.step(&[Tensor::full(f32::INFINITY, (), &CPU)?], |_| panic!(
            "overflow"
        ))?
    );
    assert!(s.get_scale() <= low);
    let mut s = LossScaler::dynamic(high, 2., 0.5, 1)?;
    assert!(s.step(&[Tensor::full(1f32, (), &CPU)?], |_| Ok(()))?);
    assert!(s.get_scale() >= high);
    Ok(())
}
