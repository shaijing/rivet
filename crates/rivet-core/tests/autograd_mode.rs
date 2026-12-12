#![cfg(feature = "autograd")]

use rivet_core::{
    BackendOp, DType, Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, GradModeGuard, enable_grad, is_grad_enabled, no_grad},
};

fn assert_rejected<T>(result: Result<T>, op: &str) {
    let Err(Error::Autograd(err)) = result else {
        panic!("expected an autograd error for {op}")
    };
    assert_eq!(err.kind, AutogradErrorKind::BackwardUnsupported);
    assert_eq!(err.op, op);
}

#[test]
fn mode_restores_through_nested_scopes_errors_and_unwinding() -> Result<()> {
    let x = Tensor::full(2f32, (), &Device::Cpu)?.require_grad()?;
    assert!(is_grad_enabled());
    let result = no_grad(|| -> Result<()> {
        assert!(!is_grad_enabled());
        assert!(!x.square()?.requires_grad());
        enable_grad(|| -> Result<()> {
            assert!(x.square()?.requires_grad());
            assert!(!no_grad(|| x.square())?.requires_grad());
            assert!(is_grad_enabled());
            Ok(())
        })?;
        assert!(!is_grad_enabled());
        x.check_detached("test")?;
        Ok(())
    });
    assert_rejected(result, "test");
    assert!(is_grad_enabled());
    assert!(std::panic::catch_unwind(|| no_grad(|| panic!("unwind"))).is_err());
    assert!(is_grad_enabled());
    Ok(())
}

#[test]
fn workers_have_independent_modes_and_can_install_the_callers_mode() -> Result<()> {
    let x = Tensor::full(1f64, (), &Device::Cpu)?.require_grad()?;
    no_grad(|| {
        let enabled = is_grad_enabled();
        std::thread::scope(|s| {
            s.spawn(|| -> Result<()> {
                assert!(x.square()?.requires_grad());
                {
                    let _guard = GradModeGuard::new(enabled);
                    assert!(!x.square()?.requires_grad());
                }
                assert!(is_grad_enabled());
                Ok(())
            })
            .join()
            .unwrap()
        })
    })
}

#[test]
fn ownership_requires_detach_and_release_of_saved_values() -> Result<()> {
    let x = Tensor::full(1f32, (), &Device::Cpu)?.require_grad()?;
    let id = x.id();
    assert!(x.is_uniquely_owned());
    let x = x.try_into_exclusive().unwrap_err();
    assert_eq!(x.id(), id);
    assert!(x.is_leaf());
    let other = Tensor::full(3f32, (), &Device::Cpu)?;
    let product = x.mul(&other)?;
    let other = other.try_into_exclusive().unwrap_err();
    let detached = x.detach();
    drop(x);
    // Only the constant is saved for this multiplication.
    assert!(detached.try_into_exclusive().is_ok());
    let detached_product = product.detach();
    let detached_product = detached_product.try_into_exclusive().unwrap_err();
    drop(product);
    assert!(detached_product.try_into_exclusive().is_ok());
    assert!(other.try_into_exclusive().is_ok());
    Ok(())
}

#[test]
fn data_extraction_always_requires_explicit_detach() -> Result<()> {
    let leaf = Tensor::full(2f32, [2], &Device::Cpu)?.require_grad()?;
    let loss = leaf.square()?.sum_all()?;
    for enabled in [true, false] {
        let _guard = GradModeGuard::new(enabled);
        assert_rejected(loss.cpu_view(), "cpu_view");
        assert_rejected(loss.to_scalar::<f32>(), "to_scalar");
        assert_rejected(loss.to_bool(), "to_bool");
        assert_rejected(leaf.read_scalar_at::<f32>(0), "read_scalar_at");
        assert_rejected(leaf.to_vec::<f32>(), "to_vec");
        assert_rejected(leaf.with_cpu_storage(|_, _| Ok(())), "with_cpu_storage");
        assert_rejected(
            leaf.for_each::<f32, _>(|_| panic!("must not run")),
            "for_each",
        );
        assert_eq!(loss.detach().to_scalar::<f32>()?, 8.);
    }
    Ok(())
}

#[cfg(feature = "tensor-io")]
#[test]
fn validate_whole_archive_before_writing() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use std::{collections::BTreeMap, fs};
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("data");
    fs::write(&path, b"original")?;
    let x = Tensor::full(4f64, (), &Device::Cpu)?.require_grad()?;
    let batch = BTreeMap::from([("first".into(), x.detach()), ("second".into(), x.clone())]);
    assert_rejected(x.write_npy(&path), "write_npy");
    assert_rejected(Tensor::write_npz(&path, &batch, false), "write_npz");
    assert_rejected(
        no_grad(|| Tensor::write_safetensors(&path, &batch)),
        "write_safetensors",
    );
    assert_eq!(fs::read(&path)?, b"original");
    x.detach().write_npy(&path)?;
    assert_eq!(Tensor::read_npy(path)?.to_scalar::<f64>()?, 4.);
    Ok(())
}

#[test]
fn backward_support_is_limited_to_implemented_rules_and_dtypes() -> Result<()> {
    let x = Tensor::full(1f32, [2], &Device::Cpu)?.require_grad()?;
    for op in [
        BackendOp::Narrow,
        BackendOp::Get,
        BackendOp::GetOnDim,
        BackendOp::Slice,
        BackendOp::Diagonal,
        BackendOp::Gather,
        BackendOp::IndexSelect,
        BackendOp::Unfold,
        BackendOp::WhereCond,
        BackendOp::Exp,
        BackendOp::Log,
        BackendOp::Relu,
        BackendOp::Softmax,
        BackendOp::LayerNorm,
        BackendOp::RmsNorm,
        BackendOp::Add,
        BackendOp::Mul,
        BackendOp::Square,
        BackendOp::SumAll,
        BackendOp::Mean,
        BackendOp::Max,
        BackendOp::Min,
        BackendOp::Prod,
        BackendOp::Sum,
        BackendOp::Matmul,
        BackendOp::Dot,
        BackendOp::Mv,
        BackendOp::BroadcastMatmul,
        BackendOp::Transpose,
        BackendOp::Reshape,
        BackendOp::Div,
        BackendOp::Neg,
        BackendOp::CopyTo,
    ] {
        assert!(x.device().supports(op, x.dtype()));
        for dtype in [DType::F32, DType::F64] {
            assert!(x.supports_backward(op, dtype));
        }
        for dtype in [DType::U8, DType::I64, DType::F16, DType::BF16] {
            assert!(!x.supports_backward(op, dtype));
        }
    }
    for op in [BackendOp::Floor, BackendOp::Sign, BackendOp::Ceil] {
        assert!(x.device().supports(op, x.dtype()));
        assert!(!x.supports_backward(op, x.dtype()));
    }
    assert!(
        x.broadcast_mul(&x)?
            .broadcast_add(&x)?
            .sum_all()?
            .requires_grad()
    );
    let b = Tensor::full(1f32, (), &Device::Cpu)?;
    assert!(b.broadcast_mul(&x)?.requires_grad());
    assert!(x.broadcast_add(&b)?.requires_grad());
    assert_rejected(x.floor(), "floor");
    assert!(Tensor::cat(&[&x.detach(), &x], 0)?.requires_grad());
    assert!(x.detach().sub(&x)?.requires_grad());
    assert!(x.detach().matmul(&x)?.requires_grad());
    assert!(x.log_sum_exp(&[])?.requires_grad());
    assert!(!x.gt(&b)?.requires_grad());
    assert!(!no_grad(|| x.log_sum_exp(&[]))?.requires_grad());
    Ok(())
}
