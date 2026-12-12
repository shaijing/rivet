#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, value_and_grad},
};

const CPU: Device = Device::Cpu;

#[test]
fn promotion_materializes_logical_values_and_keeps_leaf_identity_separate() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let q = Tensor::arange(0f32, 12., &CPU)?
            .to_dtype(dtype)?
            .reshape([3, 4])?
            .narrow(1, 1, 2)?
            .transpose(0, 1)?;
        assert!(q.require_grad().is_err());
        let p = q.require_grad_f32()?;
        let another = q.require_grad_f32()?;
        assert!(p.is_leaf() && p.is_contiguous());
        assert_eq!(p.dtype(), DType::F32);
        assert_eq!(p.dims(), [2, 3]);
        assert_eq!(p.detach().to_vec::<f32>()?, [1., 5., 9., 2., 6., 10.]);
        assert!(!p.same_storage(&q) && !p.same_storage(&another));
        assert_eq!(q.logical_bytes(), 2 * 6);
        assert_eq!(p.storage_bytes(), 4 * 6);
        let loss = p.square()?.sum_all()?;
        rivet_core::autograd::backward_retain(&loss, None)?;
        let first = p.grad()?.expect("first gradient");
        assert_eq!(first.dtype(), DType::F32);
        assert_eq!(first.storage_bytes(), 4 * 6);
        assert_eq!(first.to_vec::<f32>()?, [2., 10., 18., 4., 12., 20.]);
        loss.backward()?;
        assert_eq!(
            p.grad()?.expect("accumulated gradient").to_vec::<f32>()?,
            [4., 20., 36., 8., 24., 40.]
        );
        assert!(q.grad()?.is_none() && another.grad()?.is_none());
        let empty = q.narrow(1, 0, 0)?.require_grad_f32()?;
        empty.sum_all()?.backward()?;
        assert_eq!(empty.grad()?.expect("empty gradient").dims(), [2, 0]);
    }
    Ok(())
}

#[test]
fn promotion_does_not_implicitly_downcast_or_reinterpret_non_half_inputs() -> Result<()> {
    for dtype in [DType::I32, DType::U8, DType::F32, DType::F64] {
        let x = Tensor::zeros((), dtype, &CPU)?;
        let Err(Error::Autograd(err)) = x.require_grad_f32() else {
            panic!("expected invalid leaf")
        };
        assert_eq!(err.kind, AutogradErrorKind::InvalidLeaf);
        assert_eq!(err.op, "require_grad_f32");
        assert_eq!(err.dtype, dtype);
    }
    Ok(())
}

#[test]
fn summation_and_gradient_slots_use_f32_after_promotion() -> Result<()> {
    for (dtype, rounded) in [(DType::F16, 2048f32), (DType::BF16, 256.)] {
        let q = Tensor::ones(4096, dtype, &CPU)?;
        assert_eq!(
            q.sum_all()?.to_dtype(DType::F32)?.to_scalar::<f32>()?,
            rounded
        );
        assert_eq!(q.mean_all()?.to_dtype(DType::F32)?.to_scalar::<f32>()?, 1.);
        let p = q.require_grad_f32()?;
        assert_eq!(p.sum_all()?.detach().to_scalar::<f32>()?, 4096.);
        let x = Tensor::ones((), dtype, &CPU)?.require_grad_f32()?;
        x.broadcast_as(4096)?.sum_all()?.backward()?;
        x.backward()?;
        assert_eq!(x.grad()?.expect("gradient").to_scalar::<f32>()?, 4097.);
    }
    Ok(())
}

#[test]
fn f32_gradients_match_f64_at_stored_inputs() -> Result<()> {
    let input = Tensor::from_slice(&[0.101f64, -0.333, 1.124, -3.81, -0.8], 5, &CPU)?;
    let f = value_and_grad(|t| t.square()?.mean_all());
    for dtype in [DType::F16, DType::BF16] {
        let q = input.to_dtype(dtype)?;
        let reference = q.to_dtype(DType::F64)?;
        assert_ne!(input.to_vec::<f64>()?, reference.to_vec::<f64>()?);
        let (expected_loss, expected_dx) = f(&reference)?;
        let p = q.require_grad_f32()?;
        let (loss, dx) = f(&p)?;
        for (actual, expected) in [(loss, expected_loss), (dx, expected_dx)] {
            assert_eq!(actual.dtype(), DType::F32);
            for (a, b) in actual
                .to_vec::<f32>()?
                .into_iter()
                .zip(expected.to_vec::<f64>()?)
            {
                assert!(
                    (f64::from(a) - b).abs() <= 1e-8 + 2e-6 * b.abs(),
                    "{a} vs {b}"
                );
            }
        }
        assert!(p.grad()?.is_none());
    }
    Ok(())
}

#[test]
fn forward_overflow_and_underflow_are_distinct_from_gradient_range() -> Result<()> {
    for (dtype, power, low, promoted) in [
        (DType::F16, 8, f32::INFINITY, 65536.),
        (DType::F16, -14, 0., 2f32.powi(-28)),
        (DType::BF16, 64, f32::INFINITY, f32::INFINITY),
        (DType::BF16, -68, 0., f32::from_bits(1 << 13)),
        (DType::BF16, -80, 0., 0.),
    ] {
        let v = 2f32.powi(power);
        let q = Tensor::full(v, (), &CPU)?.to_dtype(dtype)?;
        assert_eq!(q.square()?.to_dtype(DType::F32)?.to_scalar::<f32>()?, low);
        let p = q.require_grad_f32()?;
        let y = p.square()?;
        assert_eq!(y.detach().to_scalar::<f32>()?, promoted);
        y.backward()?;
        assert_eq!(
            p.grad()?.expect("leaf gradient").to_scalar::<f32>()?,
            2. * v
        );
    }
    Ok(())
}
