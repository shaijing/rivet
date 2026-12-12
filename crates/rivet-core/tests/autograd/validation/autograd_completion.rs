#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, grad_wrt, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

fn check_direction(
    f: impl Fn(&Tensor) -> Result<Tensor>,
    x: &Tensor,
    u: &Tensor,
    v: &Tensor,
) -> Result<()> {
    let (y, pb) = vjp(&f, x)?;
    assert_eq!(y.shape(), v.shape());
    let adjoint = pb.apply(v)?.mul(u)?.sum_all()?.to_scalar::<f64>()?;
    for h in [1e-5, 1e-6] {
        let step = u.mul_scalar(h)?;
        let delta = f(&x.add(&step)?)?.sub(&f(&x.sub(&step)?)?)?;
        let numeric = delta.mul(v)?.sum_all()?.to_scalar::<f64>()? / (2. * h);
        assert!(
            (adjoint - numeric).abs() <= 1e-7 + 1e-5 * numeric.abs(),
            "{adjoint} != {numeric}"
        );
    }
    Ok(())
}

#[test]
fn nonlinear_directional_and_second_order_checks() -> Result<()> {
    let x = Tensor::from_slice(&[0.25, 0.4, 0.8, 0.6, 0.5, 0.3], [2, 3], &CPU)?.t()?;
    let u = Tensor::from_slice(&[-1., 2., 3., 2., -1., 1.], [3, 2], &CPU)?;
    let v = Tensor::from_slice(&[-0.25, 0.6], 2, &CPU)?.broadcast_as([3, 2])?;
    let f = |t: &Tensor| {
        t.sin()?
            .mul(&t.sigmoid()?)?
            .add(&t.powf(3.)?)?
            .log_softmax(1)
    };
    check_direction(f, &x, &u, &v)?;
    check_direction(grad(|t| f(t)?.mul(&v)?.sum_all()), &x, &u, &v)?;
    assert_eq!(
        grad(grad(|t| t.powf(3.)))(&Tensor::full(2f64, (), &CPU)?)?.to_scalar::<f64>()?,
        12.
    );
    Ok(())
}

#[test]
fn contractions_preserve_empty_and_shared_edges() -> Result<()> {
    let a = Tensor::ones([3, 0], DType::F32, &CPU)?.require_grad()?;
    let b = Tensor::ones([0, 4], DType::F32, &CPU)?.require_grad()?;
    let product = a.tensordot_axes(&b, 1)?;
    assert_eq!(product.dims(), [3, 4]);
    product.sum_all()?.backward()?;
    assert_eq!(a.grad()?.unwrap().dims(), [3, 0]);
    assert_eq!(b.grad()?.unwrap().dims(), [0, 4]);
    let x = Tensor::from_slice(&[1., 2., 3., 4.], [2, 2], &CPU)?.require_grad()?;
    Tensor::einsum("ij,ji->", &[&x, &x])?.backward()?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, [2., 6., 4., 8.]);
    let parts = x.split_with_sizes(&[1, 0, 1], 0)?;
    let refs = parts.iter().collect::<Vec<_>>();
    let joined = Tensor::cat(&refs, 0)?;
    let stacked = Tensor::stack(&[&joined, &x], 1)?;
    x.zero_grad()?;
    stacked.sum_all()?.backward()?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, [2.; 4]);
    Ok(())
}

#[test]
fn repeated_training_releases_graphs_even_after_rejected_seeds() -> Result<()> {
    let mut x = Tensor::full(0.5f64, [4, 4], &CPU)?.require_grad()?;
    let coeff = Tensor::ones([4, 4], DType::F64, &CPU)?;
    let bad = Tensor::ones(1, DType::F64, &CPU)?;
    let loss = |t: &Tensor| t.mul(&coeff)?.tanh()?.square()?.mean_all();
    for _ in 0..256 {
        let old = x.weak_storage();
        let root = loss(&x)?;
        let snapshot = root.weak_storage();
        assert!(root.backward_with(&bad).is_err());
        assert!(x.grad()?.is_none());
        root.backward()?;
        let dx = x.grad()?.unwrap();
        drop(root);
        assert!(snapshot.upgrade().is_none() && coeff.is_storage_unique());
        x = no_grad(|| x.sub(&dx.mul_scalar(0.1f64)?))?.require_grad()?;
        assert!(old.upgrade().is_none());
        let df = grad_wrt(|args| loss(&args[0]), [0])?;
        let answer = df(std::slice::from_ref(&x))?;
        assert!(coeff.is_storage_unique() && !answer[0].requires_grad());
    }
    Ok(())
}

#[test]
fn integer_exponent_extremes_and_zero_do_not_lose_parity() -> Result<()> {
    let x = Tensor::from_slice(&[-1f32, 0., -1., -1.], 4, &CPU)?.require_grad()?;
    let exponents = Tensor::from_slice(&[16777217i32, 0, i32::MIN, -3], 4, &CPU)?;
    x.powi(&exponents)?.sum_all()?.backward()?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f32>()?,
        [16777216., 0., 2147483648., -3.]
    );
    Ok(())
}
