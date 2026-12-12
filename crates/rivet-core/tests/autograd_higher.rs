#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, grad, grad_wrt, no_grad, value_and_grad, vjp},
};

const CPU: Device = Device::Cpu;

fn cube(x: &Tensor) -> Result<Tensor> {
    x.square()?.mul(x)
}

#[test]
fn second_derivatives_use_the_outer_leaf_only() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?.require_grad()?;
    x.backward()?;
    let old = x.grad()?.unwrap();
    let derivative = grad(grad(cube));
    for _ in 0..2 {
        let dx = no_grad(|| derivative(&x))?;
        assert!(!dx.requires_grad());
        assert_eq!(dx.to_scalar::<f64>()?, 12.);
    }
    assert_eq!(
        grad(grad(|t| t.mul_scalar(7f64)))(&x)?.to_scalar::<f64>()?,
        0.
    );
    assert_eq!(
        grad(grad(|t| t.detach().square()))(&x)?.to_scalar::<f64>()?,
        0.
    );
    assert_eq!(x.grad()?.unwrap().id(), old.id());
    // Both the inner loss and the derivative are visible to the outer transform.
    let mixed = grad(|t| {
        let (loss, dx) = value_and_grad(cube)(t)?;
        loss.add(&dx)
    });
    assert_eq!(mixed(&x)?.to_scalar::<f64>()?, 24.);
    Ok(())
}

#[test]
fn mixed_partials_distinguish_captured_and_selected_positions() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?;
    let y = Tensor::full(3f64, (), &CPU)?;
    let first = grad_wrt(|p| p[0].square()?.mul(&p[1]), [0])?;
    let second = grad_wrt(|p| Ok(first(p)?.remove(0)), [1, 0])?;
    let grads = second(&[x.clone(), y])?;
    assert_eq!(grads[0].to_scalar::<f64>()?, 4.);
    assert_eq!(grads[1].to_scalar::<f64>()?, 6.);
    let mixed = grad(|t| grad(|z| z.mul(t))(t));
    assert_eq!(mixed(&x)?.to_scalar::<f64>()?, 1.);
    Ok(())
}

#[test]
fn saved_input_and_output_edges_are_differentiable_and_released() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?;
    let weak = x.weak_storage();
    let f = |t: &Tensor| t.log()?.add(&t.exp()?)?.add(&t.rdiv_scalar(1f64)?);
    let second = grad(grad(f))(&x)?;
    // log''(2) and (1/x)''(2) cancel.
    assert!((second.to_scalar::<f64>()? - 2f64.exp()).abs() < 1e-12);
    let (loss, dx) = value_and_grad(grad(cube))(&x)?;
    assert_eq!(loss.to_scalar::<f64>()?, 12.);
    assert_eq!(dx.to_scalar::<f64>()?, 12.);
    drop(x);
    assert!(weak.upgrade().is_none());
    Ok(())
}

#[test]
fn hessian_vector_product_through_transpose_and_matmul() -> Result<()> {
    let a = Tensor::from_slice(&[1., 2., 3., 4.], [2, 2], &CPU)?;
    let x = Tensor::from_slice(&[2., -1.], 2, &CPU)?;
    let v = Tensor::from_slice(&[-1., 3.], 2, &CPU)?;
    let energy = |t: &Tensor| a.matmul(t)?.square()?.sum_all();
    let hv = grad(|t| grad(energy)(t)?.dot(&v))(&x)?;
    let expected = a.t()?.matmul(&a.matmul(&v)?)?.mul_scalar(2f64)?;
    assert_eq!(hv.to_vec::<f64>()?, expected.to_vec::<f64>()?);
    Ok(())
}

#[test]
fn nested_pullback_is_bound_to_its_parent() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?;
    let dx = grad(|t| {
        let (_, pb) = vjp(Tensor::square, t)?;
        pb.apply(t)
    })(&x)?;
    assert_eq!(dx.to_scalar::<f64>()?, 8.);
    let mut escaped = None;
    vjp(
        |t| {
            let (y, pb) = vjp(cube, t)?;
            escaped = Some(pb);
            Ok(y)
        },
        &x,
    )?;
    assert!(
        matches!(escaped.unwrap().apply_scalar(),Err(Error::Autograd(err)) if err.kind==AutogradErrorKind::HigherOrderUnsupported)
    );
    Ok(())
}

#[test]
fn vjp_rejects_unrelated_temporary_seed() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?;
    let mut escaped = None;
    let (_, pb) = vjp(
        |t| {
            escaped = Some(t.clone());
            t.square()
        },
        &x,
    )?;
    let seed = escaped.unwrap();
    assert!(
        matches!(pb.apply(&seed), Err(Error::Autograd(e)) if e.kind == AutogradErrorKind::HigherOrderUnsupported)
    );
    let nested = grad(|t| vjp(Tensor::square, t)?.1.apply(&seed));
    assert!(
        matches!(nested(&x), Err(Error::Autograd(e)) if e.kind == AutogradErrorKind::HigherOrderUnsupported)
    );
    assert_eq!(pb.apply(&seed.detach())?.to_scalar::<f64>()?, 8.);
    Ok(())
}
