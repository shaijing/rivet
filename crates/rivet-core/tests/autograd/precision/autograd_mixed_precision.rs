#![cfg(feature = "autograd")]

use rivet_core::{
    ConvOptions, DType, Device, Result, Tensor,
    autograd::{
        AutocastGuard, MixedPrecision, autocast, checkpoint, current_autocast, grad, grad_wrt, jvp,
        vjp,
    },
};

const CPU: Device = Device::Cpu;

#[test]
fn master_identity_policy_nesting_and_thread_isolation() -> Result<()> {
    let source = Tensor::from_slice(&[1.1234f32, -0.054], 2, &CPU)?.require_grad()?;
    assert!(MixedPrecision::new(DType::F32).is_err());
    let half = MixedPrecision::new(DType::F16)?;
    let bfloat = MixedPrecision::new(DType::BF16)?;
    let master = half.master_parameter(&source)?;
    assert_ne!(source.id(), master.id());
    assert!(master.is_leaf() && master.same_storage(&source));
    let low = half.compute_copy(&source)?;
    assert!(!low.requires_grad() && low.dtype() == DType::F16);
    assert_eq!(low.logical_bytes() * 2, source.logical_bytes());
    assert_eq!(half.master_parameter(&low)?.dtype(), DType::F32);
    autocast(half, || {
        assert_eq!(current_autocast(), Some(half));
        assert_eq!(std::thread::spawn(current_autocast).join().unwrap(), None);
        let result = std::panic::catch_unwind(|| autocast(bfloat, || panic!("interrupted")));
        assert!(result.is_err());
        assert_eq!(current_autocast(), Some(half));
        let _off = AutocastGuard::new(None);
        assert_eq!(current_autocast(), None);
    });
    assert_eq!(current_autocast(), None);
    Ok(())
}

#[test]
fn matrix_snapshots_and_gradients_match_rounded_operands_and_unrounded_seeds() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let policy = MixedPrecision::new(dtype)?;
        let a = Tensor::from_slice(&[0.3f32, -0.2, 0.7, 0.13, 0.28, -0.57], [3, 2], &CPU)?.t()?;
        let b = Tensor::from_slice(&[0.25f32, -0.3, 0.7, -0.23, 0.45, 1.83], [3, 2], &CPU)?;
        let g = Tensor::from_slice(&[1.00004f32, 0.9, -1.23, 0.4], [2, 2], &CPU)?.t()?;
        let qa = policy.compute_copy(&a)?;
        let qb = policy.compute_copy(&b)?;
        let expected = qa.matmul(&qb)?.to_dtype(DType::F32)?;
        let x = a.require_grad()?;
        let y = b.require_grad()?;
        let out = autocast(policy, || x.matmul(&y))?;
        assert_eq!(out.dtype(), DType::F32);
        assert_eq!(out.detach().to_vec::<f32>()?, expected.to_vec::<f32>()?);
        let nodes = out.graph()?;
        let bytes: usize = nodes.nodes().iter().map(|n| n.snapshot_bytes).sum();
        assert_eq!(bytes, 2 * (a.elem_count() + b.elem_count()));
        autocast(policy, || {
            rivet_core::autograd::backward_retain(&out, Some(&g))
        })?;
        let da = g.matmul(&qb.to_dtype(DType::F32)?.t()?)?;
        let db = qa.to_dtype(DType::F32)?.t()?.matmul(&g)?;
        assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, da.to_vec::<f32>()?);
        assert_eq!(y.grad()?.unwrap().to_vec::<f32>()?, db.to_vec::<f32>()?);
        let old = x.grad()?.unwrap();
        out.backward_with(&g)?;
        assert_eq!(
            x.grad()?.unwrap().to_vec::<f32>()?,
            da.add(&da)?.to_vec::<f32>()?
        );
        assert_eq!(old.to_vec::<f32>()?, da.to_vec::<f32>()?);
    }
    Ok(())
}

#[test]
fn vectors_empty_batches_and_reductions_have_explicit_precision() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let policy = MixedPrecision::new(dtype)?;
        let a = Tensor::ones([2, 1, 2, 3], DType::F32, &CPU)?.require_grad()?;
        let b = Tensor::ones([1, 4, 3, 2], DType::F32, &CPU)?.require_grad()?;
        let q = Tensor::ones([2, 4096], dtype, &CPU)?;
        let x = Tensor::ones(3, dtype, &CPU)?;
        let empty = Tensor::ones([0, 4, 3], DType::F32, &CPU)?;
        autocast(policy, || -> Result<()> {
            assert_eq!(q.sum_all()?.to_scalar::<f32>()?, 8192.);
            assert_eq!(q.sum(1)?.to_vec::<f32>()?, [4096.; 2]);
            assert_eq!(q.mean_dims(&[0, 1], true)?.to_vec::<f32>()?, [1.]);
            assert_eq!(q.softmax(1)?.dtype(), DType::F32);
            assert_eq!(q.layer_norm(&[4096], None, None, 1e-5)?.dtype(), DType::F32);
            assert_eq!(x.dot(&x)?.to_scalar::<f32>()?, 3.);
            a.broadcast_matmul(&b)?.sum_all()?.backward()?;
            assert_eq!(a.grad()?.unwrap().to_vec::<f32>()?, [8.; 12]);
            assert_eq!(b.grad()?.unwrap().to_vec::<f32>()?, [4.; 24]);
            let dx = grad(|v| empty.broadcast_matmul(v)?.sum_all())(&x.to_dtype(DType::F32)?)?;
            assert_eq!(dx.to_vec::<f32>()?, [0.; 3]);
            Ok(())
        })?;
        assert_eq!(q.sum_all()?.dtype(), dtype);
    }
    Ok(())
}

#[test]
fn mixed_products_compose_with_checkpoint_higher_order_and_full_precision_fallback() -> Result<()> {
    let policy = MixedPrecision::new(DType::BF16)?;
    let x = Tensor::from_slice(&[0.3f32, -0.3], 2, &CPU)?;
    let w = Tensor::from_slice(&[0.6f32, 0.8], 2, &CPU)?;
    let f = |a: &Tensor| a.dot(a);
    let (_, pb) = autocast(policy, || vjp(|t| checkpoint(f, t), &x))?;
    let reference = policy
        .compute_copy(&x)?
        .to_dtype(DType::F32)?
        .affine(2., 0.)?;
    assert_eq!(
        pb.apply_scalar()?.to_vec::<f32>()?,
        reference.to_vec::<f32>()?
    );
    let da = grad_wrt(|p| p[0].dot(&p[1]), [0])?;
    let mixed = grad_wrt(|p| da(p)?[0].sum_all(), [1])?;
    assert_eq!(
        autocast(policy, || mixed(&[x.clone(), w.clone()]))?[0].to_vec::<f32>()?,
        [1.; 2]
    );
    let (_, jv) = autocast(policy, || jvp(f, &x, &w))?;
    assert_eq!(
        jv.to_scalar::<f32>()?,
        reference.dot(&w)?.to_scalar::<f32>()?
    );
    let x = x.to_dtype(DType::F64)?;
    let dx = autocast(policy, || grad(f)(&x))?;
    assert_eq!(dx.to_vec::<f64>()?, x.add(&x)?.to_vec::<f64>()?);
    Ok(())
}

#[test]
fn fused_linear_and_convolution_use_rounded_inputs_with_float_bias() -> Result<()> {
    let policy = MixedPrecision::new(DType::F16)?;
    let x = Tensor::from_slice(&[0.1f32, 0.3], [1, 2], &CPU)?.require_grad()?;
    let w = Tensor::from_slice(&[1.02f32, 0.73], [2, 1], &CPU)?.require_grad()?;
    let bias = Tensor::full(0.1234567f32, [1, 1], &CPU)?.require_grad()?;
    let y = autocast(policy, || bias.addmm(&x, &w, 1., 1.))?;
    let qx = policy.compute_copy(&x)?.to_dtype(DType::F32)?;
    let qw = policy.compute_copy(&w)?.to_dtype(DType::F32)?;
    let expected = bias.detach().addmm(&qx, &qw, 1., 1.)?;
    assert_eq!(y.detach().to_vec::<f32>()?, expected.to_vec::<f32>()?);
    y.sum_all()?.backward()?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, qw.to_vec::<f32>()?);
    assert_eq!(bias.grad()?.unwrap().to_vec::<f32>()?, [1.]);
    let signal = x.reshape([1, 1, 2])?;
    let filter = w.reshape([1, 1, 2])?;
    let y = autocast(policy, || {
        signal.conv1d(&filter, None, ConvOptions::default())
    })?;
    assert_eq!(y.dtype(), DType::F32);
    y.sum_all()?.backward()?;
    assert_eq!(
        w.grad()?.unwrap().to_vec::<f32>()?,
        qx.affine(2., 0.)?.to_vec::<f32>()?
    );
    Ok(())
}
