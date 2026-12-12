#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{
        Config, Tree, grad, hessian_outputs_with_aux, hvp_many_with_aux, is_grad_enabled,
        jacfwd_many_with_aux, jacrev_many_with_aux, jvp_many_with_aux, linearize_many_with_aux,
        no_grad, transform_with_aux, vjp_many_with_aux, vjp_tree,
    },
};
use std::cell::Cell;

const CPU: Device = Device::Cpu;

fn scalar(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &CPU)
}

fn values(xs: &[Tensor]) -> Result<Vec<f64>> {
    xs.iter().map(Tensor::to_scalar::<f64>).collect()
}

#[test]
fn diagnostics_do_not_receive_seeds_or_replay_with_the_maps() -> Result<()> {
    let inputs = [scalar(2.)?.require_grad()?, scalar(3.)?];
    let directions = [scalar(1.)?, scalar(-2.)?];
    let seeds = [scalar(2.)?, scalar(-1.)?];
    let calls = Cell::new(0);
    let f = |p: &[Tensor]| {
        calls.set(calls.get() + 1);
        let product = p[0].mul(&p[1])?;
        let second = p[0].square()?.add(&p[1])?;
        Ok((vec![product.clone(), second], (product, Some(p[0].clone()))))
    };
    // J = [[3, 2], [4, 1]].
    let (y, pull, aux) = vjp_many_with_aux(f, &inputs)?;
    assert_eq!(values(&y)?, [6., 7.]);
    assert!(aux.0.same_storage(&y[0]));
    assert!(aux.1.as_ref().expect("input").same_storage(&inputs[0]));
    assert!(!aux.0.requires_grad() && !aux.1.expect("input").requires_grad());
    assert!(pull.apply(&seeds[..1]).is_err());
    assert_eq!(values(&pull.apply(&seeds)?)?, [2., 3.]);
    assert_eq!(values(&pull.apply(&directions)?)?, [-5., 0.]);
    assert_eq!(calls.get(), 1);

    let (y, linear, aux) = linearize_many_with_aux(f, &inputs)?;
    assert_eq!(values(&y)?, [6., 7.]);
    assert!(!aux.0.requires_grad());
    assert_eq!(values(&linear.apply(&directions)?)?, [-1., 2.]);
    assert_eq!(values(&linear.transpose(&seeds)?)?, [2., 3.]);
    assert_eq!(calls.get(), 2);

    let (y, action, aux) = jvp_many_with_aux(f, &inputs, &directions)?;
    assert_eq!(values(&y)?, [6., 7.]);
    assert_eq!(values(&action)?, [-1., 2.]);
    assert_eq!(aux.0.to_scalar::<f64>()?, 6.);
    assert!(!aux.0.requires_grad());
    assert_eq!(calls.get(), 3);
    assert!(inputs[0].grad()?.is_none());
    Ok(())
}

#[test]
fn chunked_sweeps_and_hvp_exclude_diagnostics_from_the_result_budget() -> Result<()> {
    let inputs = [Tensor::from_slice(&[2f64, -3.], 2, &CPU)?];
    let calls = Cell::new(0);
    let f = |p: &[Tensor]| {
        calls.set(calls.get() + 1);
        Ok((vec![p[0].powf(3.)?], p[0].broadcast_as([64, 2])?))
    };
    for (blocks, aux) in [
        jacfwd_many_with_aux(f, &inputs, 1)?,
        jacrev_many_with_aux(f, &inputs, 1)?,
    ] {
        assert_eq!(blocks[0][0].to_vec::<f64>()?, [12., 0., 0., 27.]);
        assert_eq!(aux.dims(), [64, 2]);
        assert!(!aux.requires_grad());
    }
    assert_eq!(calls.get(), 2);
    let (blocks, aux) = hessian_outputs_with_aux(f, &inputs, 1, 64)?;
    assert_eq!(blocks[0][0][0].dims(), [2, 2, 2]);
    assert_eq!(
        blocks[0][0][0].to_vec::<f64>()?,
        [12., 0., 0., 0., 0., 0., 0., -18.]
    );
    assert!(!aux.requires_grad());
    assert_eq!(calls.get(), 3);

    let (action, aux) = hvp_many_with_aux(
        |p| {
            let (outputs, aux) = f(p)?;
            Ok((outputs[0].sum_all()?, aux))
        },
        &inputs,
        &[Tensor::from_slice(&[2f64, 1.], 2, &CPU)?],
    )?;
    assert_eq!(action[0].to_vec::<f64>()?, [24., -18.]);
    assert!(!aux.requires_grad());
    assert_eq!(calls.get(), 4);
    Ok(())
}

#[test]
fn only_the_primary_projection_participates_in_outer_derivatives() -> Result<()> {
    let x = scalar(2.)?;
    let derivative = grad(|t| {
        let args = std::slice::from_ref(t);
        let (y, dy, aux) = jvp_many_with_aux(
            |p| {
                let square = p[0].square()?;
                Ok((vec![square.clone()], square))
            },
            args,
            args,
        )?;
        assert!(y[0].requires_grad() && dy[0].requires_grad());
        assert!(!aux.requires_grad());
        y[0].add(&dy[0])?.add(&aux)
    });
    // The primary and action contribute d(t² + 2t²)/dt, the diagnostic adds zero.
    assert_eq!(derivative(&x)?.to_scalar::<f64>()?, 12.);
    let third = grad(|t| {
        let (h, aux) = hessian_outputs_with_aux(
            |p| Ok((vec![p[0].powf(4.)?], p[0].clone())),
            std::slice::from_ref(t),
            1,
            8,
        )?;
        h[0][0][0].add(&aux)
    });
    assert_eq!(third(&x)?.to_scalar::<f64>()?, 48.);
    Ok(())
}

#[test]
fn tree_adapter_preserves_configuration_and_releases_the_primal_graph() -> Result<()> {
    let x = scalar(3.)?;
    let weak = x.weak_storage();
    let params = Tree::List(vec![Tree::Leaf(x), Tree::Static(Config::Integer(7))]);
    let ((_, pull), aux) = transform_with_aux(
        |tree: &Tree| {
            let Tree::List(fields) = tree else {
                unreachable!()
            };
            let Tree::Leaf(t) = &fields[0] else {
                unreachable!()
            };
            let y = t.square()?;
            Ok((
                Tree::Tuple(vec![Tree::Leaf(y.clone())]),
                Tree::List(vec![Tree::Leaf(y), fields[1].clone()]),
            ))
        },
        |primary| vjp_tree(primary, params),
    )?;
    let Tree::List(dx) = pull.apply(&Tree::Tuple(vec![Tree::Leaf(scalar(2.)?)]))? else {
        unreachable!()
    };
    let [Tree::Leaf(value), Tree::Static(Config::None)] = &dx[..] else {
        panic!("gradient tree")
    };
    assert_eq!(value.to_scalar::<f64>()?, 12.);
    drop(pull);
    assert!(weak.upgrade().is_none());
    let Tree::List(fields) = aux else {
        unreachable!()
    };
    let [Tree::Leaf(y), Tree::Static(Config::Integer(7))] = &fields[..] else {
        panic!("auxiliary tree")
    };
    assert_eq!(y.to_scalar::<f64>()?, 9.);
    assert!(!y.requires_grad());
    Ok(())
}

#[test]
fn adapter_rejects_missing_or_repeated_evaluation_and_preserves_errors() -> Result<()> {
    let x = scalar(2.)?;
    let f = |t: &Tensor| Ok((t.square()?, t.clone()));
    assert!(transform_with_aux(f, |_| Ok(())).is_err());
    assert!(
        transform_with_aux(f, |primary| {
            primary(&x)?;
            primary(&x)
        })
        .is_err()
    );
    no_grad(|| {
        let bad = linearize_many_with_aux(
            |_| Err::<(Vec<Tensor>, Tensor), _>(Error::StorageOutOfBounds),
            std::slice::from_ref(&x),
        );
        assert!(matches!(bad, Err(Error::StorageOutOfBounds)));
        assert!(!is_grad_enabled());
    });
    assert!(is_grad_enabled());
    let ((_, pull), aux) = transform_with_aux(f, |primary| rivet_core::autograd::vjp(primary, &x))?;
    assert_eq!(pull.apply_scalar()?.to_scalar::<f64>()?, 4.);
    assert_eq!(aux.to_scalar::<f64>()?, 2.);
    Ok(())
}
