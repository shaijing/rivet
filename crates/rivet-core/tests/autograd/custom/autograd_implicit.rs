#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{
        ImplicitOperator, SolveOptions, custom_linear_solve, custom_root, grad, is_grad_enabled,
        jvp, jvp_many, vjp_many,
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

const CPU: Device = Device::Cpu;
const TOL: SolveOptions = SolveOptions {
    rtol: 1e-11,
    atol: 1e-12,
};

fn scalar(value: f64) -> Result<Tensor> {
    Tensor::full(value, (), &CPU)
}

fn close(x: &Tensor, expected: &[f64]) -> Result<()> {
    let actual = x.to_vec::<f64>()?;
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-10, "{actual:?} vs {expected:?}");
    }
    Ok(())
}

fn richardson(op: &ImplicitOperator, b: &Tensor) -> Result<Tensor> {
    assert!(!is_grad_enabled() && !b.requires_grad());
    let mut x = b.zeros_like()?;
    for _ in 0..60 {
        x = x.add(&b.sub(&op.apply(&x)?)?.mul_scalar(0.25f64)?)?;
    }
    Ok(x)
}

#[test]
fn nonsymmetric_system_uses_transpose_and_differentiates_matrix_and_rhs() -> Result<()> {
    let a = Tensor::from_slice(&[2f64, 1., 0., 3.], [2, 2], &CPU)?;
    let b = Tensor::from_slice(&[4f64, 6.], 2, &CPU)?;
    let xs = [a, b];
    let calls = Arc::new(AtomicUsize::new(0));
    let solve = |args: &[Tensor]| {
        let count = calls.clone();
        let x = custom_linear_solve(
            |v, p| p[0].matmul(v),
            &args[1],
            &args[..1],
            richardson,
            move |at, rhs| {
                count.fetch_add(1, Relaxed);
                close(&at.apply(&rhs.ones_like()?)?, &[2., 4.])?;
                richardson(at, rhs)
            },
            TOL,
        )?;
        Ok(vec![x])
    };
    let da = Tensor::from_slice(&[1f64, 0., 0., 0.], [2, 2], &CPU)?;
    let db = Tensor::from_slice(&[3f64, 3.], 2, &CPU)?;
    let (value, dx) = jvp_many(solve, &xs, &[da, db])?;
    close(&value[0], &[1., 2.])?;
    close(&dx[0], &[0.5, 1.])?;
    assert_eq!(calls.load(Relaxed), 0);
    let (_, pull) = vjp_many(solve, &xs)?;
    let seed = Tensor::from_slice(&[2f64, 3.], 2, &CPU)?;
    let gradients = pull.apply(std::slice::from_ref(&seed))?;
    close(&gradients[0], &[-1., -2., -2. / 3., -4. / 3.])?;
    close(&gradients[1], &[1., 2. / 3.])?;
    close(&pull.apply(&[seed.neg()?])?[1], &[-1., -2. / 3.])?;
    assert_eq!(calls.load(Relaxed), 2);
    Ok(())
}

fn fixed_point(op: &ImplicitOperator, initial: &Tensor) -> Result<Tensor> {
    assert!(!is_grad_enabled() && !initial.requires_grad());
    let mut x = initial.clone();
    for _ in 0..30 {
        x = x.sub(&op.apply(&x)?)?;
    }
    Ok(x)
}

fn scalar_solve(op: &ImplicitOperator, b: &Tensor) -> Result<Tensor> {
    b.div(&op.apply(&b.ones_like()?)?)
}

#[test]
fn nonlinear_fixed_point_has_implicit_parameter_derivative() -> Result<()> {
    let p = scalar(0.5f64.atanh() - 0.125)?;
    let root = |p: &Tensor| {
        custom_root(
            |x, args| x.sub(&x.mul_scalar(0.25f64)?.add(&args[0])?.tanh()?),
            &scalar(0.)?,
            std::slice::from_ref(p),
            fixed_point,
            scalar_solve,
            scalar_solve,
            TOL,
        )
    };
    // x = tanh(x/4+p). At x=1/2, dx/dp = (3/4)/(1-3/16).
    let (x, dx) = jvp(root, &p, &scalar(2.)?)?;
    close(&x, &[0.5])?;
    close(&dx, &[24. / 13.])?;
    close(&grad(root)(&p)?, &[12. / 13.])?;
    assert!(grad(grad(root))(&p).is_err());
    Ok(())
}

#[test]
fn reject_unconverged_solutions_nonlinear_matvec_and_bad_adjoint_before_commit() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let twice = |t: &Tensor, _: &[Tensor]| t.mul_scalar(2f64);
    assert!(custom_linear_solve(twice, &x, &[], |_, b| b.zeros_like(), scalar_solve, TOL).is_err());
    assert!(
        custom_linear_solve(|t, _| t.square(), &x, &[], scalar_solve, scalar_solve, TOL).is_err()
    );
    assert!(
        custom_root(
            |t, p| t.sub(&p[0]),
            &scalar(0.)?,
            std::slice::from_ref(&x),
            |_, initial| Ok(initial.clone()),
            scalar_solve,
            scalar_solve,
            TOL
        )
        .is_err()
    );
    let y = custom_linear_solve(twice, &x, &[], scalar_solve, |_, b| b.zeros_like(), TOL)?;
    assert!(y.backward().is_err());
    assert!(x.grad()?.is_none());
    assert!(is_grad_enabled());
    custom_linear_solve(twice, &x, &[], scalar_solve, scalar_solve, TOL)?.backward()?;
    close(&x.grad()?.unwrap(), &[0.5])?;
    Ok(())
}

#[test]
fn large_diagonal_operator_needs_only_vector_storage() -> Result<()> {
    let x = Tensor::full(4f32, 65_536, &CPU)?;
    let solve = |b: &Tensor| {
        custom_linear_solve(
            |t, _| t.mul_scalar(2f32),
            b,
            &[],
            scalar_solve,
            scalar_solve,
            SolveOptions::default(),
        )
    };
    // A dense Jacobian would occupy 16 GiB.
    let dx = grad(|b| solve(b)?.sum_all())(&x)?;
    assert_eq!(dx.dims(), x.dims());
    assert_eq!(dx.sum_all()?.to_scalar::<f32>()?, 32_768.);
    Ok(())
}
