#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{
        grad, grad_wrt, hessian, hvp, jacfwd, jacfwd_many, jacrev, jvp, linearize, value_and_grad,
        vjp,
    },
};
use std::cell::Cell;

const CPU: Device = Device::Cpu;

#[derive(Clone, Copy, Debug)]
enum Op {
    Grad,
    ValueAndGrad,
    Jvp,
    Vjp,
    Linearize,
    Jacfwd,
    Jacrev,
    Hessian,
    Hvp,
}

const OPS: [Op; 9] = [
    Op::Grad,
    Op::ValueAndGrad,
    Op::Jvp,
    Op::Vjp,
    Op::Linearize,
    Op::Jacfwd,
    Op::Jacrev,
    Op::Hessian,
    Op::Hvp,
];

fn evaluate(ops: &[Op], x: &Tensor, calls: &Cell<usize>) -> Result<Tensor> {
    let Some((op, inner)) = ops.split_last() else {
        calls.set(calls.get() + 1);
        return x.powf(7.);
    };
    let f = |t: &Tensor| evaluate(inner, t, calls);
    match op {
        Op::Grad => grad(f)(x),
        Op::ValueAndGrad => {
            let (y, dy) = value_and_grad(f)(x)?;
            y.add(&dy)
        }
        Op::Jvp => Ok(jvp(f, x, &x.affine(2., 0.)?)?.1),
        Op::Vjp => vjp(f, x)?.1.apply(&x.square()?),
        Op::Linearize => linearize(f, x)?.1.apply_one(&x.neg()?),
        Op::Jacfwd => jacfwd(f)(x),
        Op::Jacrev => jacrev(f)(x),
        Op::Hessian => hessian(f)(x),
        Op::Hvp => hvp(f, x, &x.square()?),
    }
}

// Apply each scalar adapter to x^power algebraically. Every direction
// and seed is itself a function of x, visible to subsequent transforms.
fn expected(ops: &[Op], power: i32, x: f64) -> f64 {
    let Some((op, outer)) = ops.split_first() else {
        return x.powi(power);
    };
    let next = |shift| expected(outer, power + shift, x);
    let n = f64::from(power);
    match op {
        Op::Grad | Op::Jacfwd | Op::Jacrev => n * next(-1),
        Op::ValueAndGrad => next(0) + n * next(-1),
        Op::Jvp => 2. * n * next(0),
        Op::Vjp => n * next(1),
        Op::Linearize => -n * next(0),
        Op::Hessian => n * (n - 1.) * next(-2),
        Op::Hvp => n * (n - 1.) * next(0),
    }
}

#[test]
fn ordered_scalar_pairs_and_triples() -> Result<()> {
    let point = 1.25;
    let x = Tensor::full(point, (), &CPU)?.require_grad()?;
    let check = |ops: &[Op]| -> Result<()> {
        let calls = Cell::new(0);
        let y = evaluate(ops, &x, &calls).unwrap_or_else(|e| panic!("{ops:?}: {e}"));
        let reference = expected(ops, 7, point);
        let actual = y.to_scalar::<f64>()?;
        assert!(
            (actual - reference).abs() <= 2e-13 * reference.abs(),
            "{ops:?}: {actual} != {reference}"
        );
        assert_eq!(calls.get(), 1, "{ops:?}");
        assert!(!y.requires_grad() && x.grad()?.is_none(), "{ops:?}");
        Ok(())
    };
    for a in OPS {
        for b in OPS {
            check(&[a, b])?;
            for c in OPS {
                check(&[a, b, c])?;
            }
        }
    }
    Ok(())
}

#[test]
fn mixed_seed_direction_and_broadcast_parameter() -> Result<()> {
    let x = Tensor::arange(1f64, 7., &CPU)?.reshape([3, 2])?.t()?;
    let p = Tensor::from_slice(&[2f64, -1., 0.5], 3, &CPU)?;
    let d = x.affine(1., -2.)?;
    let s = x.affine(-1., 3.)?;
    let inputs = [x, p, d, s];
    let [t, w, u, v] = &inputs;
    let calls = Cell::new(0);
    let objective = |args: &[Tensor]| {
        let model = |z: &Tensor| {
            calls.set(calls.get() + 1);
            args[1].broadcast_mul(&z.powf(3.)?)
        };
        let push = |z: &Tensor| linearize(model, z)?.1.apply_one(&args[2]);
        vjp(push, &args[0])?.1.apply(&args[3])?.sum_all()
    };
    let gradients = grad_wrt(objective, [0, 1, 2, 3])?(&inputs)?;
    assert_eq!(calls.get(), 1);
    // Scalar objective is sum(6 * t * w * u * v).
    let reference = [
        u.mul(v)?.broadcast_mul(w)?,
        t.mul(u)?.mul(v)?.sum(0)?,
        t.mul(v)?.broadcast_mul(w)?,
        t.mul(u)?.broadcast_mul(w)?,
    ];
    for (actual, want) in gradients.iter().zip(reference) {
        assert_eq!(actual.dims(), want.dims());
        assert_eq!(
            actual.to_vec::<f64>()?,
            want.affine(6., 0.)?.to_vec::<f64>()?
        );
    }
    let ds = grad_wrt(objective, [3])?;
    let blocks = jacfwd_many(ds, &inputs, 2)?;
    assert_eq!(calls.get(), 2);
    assert_eq!(blocks[0][2].dims(), [2, 3, 2, 3]);
    let diagonal = t.broadcast_mul(w)?.affine(6., 0.)?.flatten_all()?.diag(0)?;
    assert_eq!(blocks[0][2].to_vec::<f64>()?, diagonal.to_vec::<f64>()?);
    Ok(())
}

#[test]
fn rectangular_jacobians_and_directional_curvature() -> Result<()> {
    let a = Tensor::from_slice(&[0.5f64, 2., -2., -1., 3., 1.], [3, 2], &CPU)?.t()?;
    let x = Tensor::from_slice(&[-2f64, 1.5, 3.], 3, &CPU)?;
    let d = Tensor::from_slice(&[4f64, 0.5, -1.], 3, &CPU)?;
    let v = Tensor::from_slice(&[0.5f64, 1.5, 2.], 3, &CPU)?;
    let calls = Cell::new(0);
    let f = |t: &Tensor| {
        calls.set(calls.get() + 1);
        a.matmul(t)?.powf(3.)
    };
    let forward = grad(|t| jacfwd(jacrev(f))(t)?.sum_all())(&x)?;
    let reverse = grad(|t| jacrev(jacfwd(f))(t)?.sum_all())(&x)?;
    assert_eq!(calls.get(), 2);
    let reference = a
        .t()?
        .mv(&a.sum(1)?.square()?)?
        .affine(6., 0.)?
        .to_vec::<f64>()?;
    assert_eq!(forward.to_vec::<f64>()?, reference);
    assert_eq!(reverse.to_vec::<f64>()?, reference);

    let action = |t: &Tensor| hvp(|z| z.powf(4.)?.sum_all(), t, &d);
    let (_, mixed) = jvp(jacrev(action), &x, &v)?;
    assert_eq!(mixed.dims(), [3, 3]);
    assert_eq!(
        mixed.to_vec::<f64>()?,
        d.mul(&v)?.affine(24., 0.)?.diag(0)?.to_vec::<f64>()?
    );
    Ok(())
}
