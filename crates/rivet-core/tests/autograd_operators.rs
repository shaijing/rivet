#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Result, Tensor,
    autograd::{
        Tree, directional_derivative, directional_many, directional_tree, grad, hessian,
        hessian_operator, hessian_operator_tree, jacobian_operator, jacobian_operator_tree, vjp,
    },
};
const CPU: Device = Device::Cpu;
fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}

#[test]
fn operators_reuse_primal_and_differentiate_seeds() -> Result<()> {
    let x = scalar(2.)?;
    let mut calls = 0;
    let h = hessian_operator(
        |t| {
            calls += 1;
            t.powf(4.)
        },
        &x,
    )?;
    let j = jacobian_operator(
        |t| {
            calls += 1;
            t.powf(4.)
        },
        &x,
    )?;
    assert_eq!(calls, 2);
    for direction in [1., 2., -1.] {
        let v = scalar(direction)?;
        assert_eq!(h.apply_one(&v)?.to_scalar::<f64>()?, 48. * direction);
        assert_eq!(h.transpose_one(&v)?.to_scalar::<f64>()?, 48. * direction);
        assert_eq!(j.apply_one(&v)?.to_scalar::<f64>()?, 32. * direction);
        assert_eq!(j.transpose_one(&v)?.to_scalar::<f64>()?, 32. * direction);
    }
    let (_, pb) = vjp(|t| t.powf(4.), &x)?;
    assert_eq!(grad(|s| pb.apply(s))(&x)?.to_scalar::<f64>()?, 32.);
    let seeds = Tensor::from_slice(&[1f64, -1., 0.], 3, &CPU)?;
    assert_eq!(
        grad(|s| pb.apply_batched(s, 2)?.sum_all())(&seeds)?.to_vec::<f64>()?,
        [32.; 3]
    );
    assert_eq!(grad(|s| h.apply_one(s))(&x)?.to_scalar::<f64>()?, 48.);
    assert_eq!(grad(|s| h.transpose_one(s))(&x)?.to_scalar::<f64>()?, 48.);
    assert_eq!(
        grad(|t| hessian_operator(|s| s.powf(4.), t)?.apply_one(t))(&x)?.to_scalar::<f64>()?,
        144.
    );
    Ok(())
}

#[test]
fn nested_directions_keep_primal_and_all_outer_dependencies() -> Result<()> {
    let x = scalar(2.)?;
    let mut calls = 0;
    let directions = vec![x.clone(); 10];
    let result = directional_derivative(
        |t| {
            calls += 1;
            t.exp()
        },
        &x,
        &directions,
    )?;
    assert_eq!(calls, 1);
    assert!((result.to_scalar::<f64>()? - 1024. * 2f64.exp()).abs() < 1e-11);
    let dx =
        grad(|t| directional_derivative(|s| s.powf(4.), t, &[t.clone(), t.square()?, t.clone()]))(
            &x,
        )?;
    // 24 x · x · x² · x = 24 x⁵.
    assert_eq!(dx.to_scalar::<f64>()?, 1920.);
    let mixed = directional_many(
        |p| Ok(vec![p[0].square()?.mul(&p[1])?, p[1].clone()]),
        &[x.clone(), scalar(3.)?],
        &[
            vec![scalar(1.)?, scalar(0.)?],
            vec![scalar(0.)?, scalar(1.)?],
        ],
    )?;
    assert_eq!(mixed[0].to_scalar::<f64>()?, 4.);
    assert_eq!(mixed[1].to_scalar::<f64>()?, 0.);
    assert!(directional_derivative(Tensor::sin, &x, &[]).is_err());
    Ok(())
}

#[test]
fn structured_products_and_dense_comparison() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3.], 3, &CPU)?;
    let v = Tensor::from_slice(&[-1f64, 2., 0.25], 3, &CPU)?;
    let loss = |p: &Tensor| p.sin()?.sum_all();
    let h = hessian(loss)(&x)?.mv(&v)?;
    let model = |p: &Tree| {
        let Tree::Leaf(t) = p else { unreachable!() };
        loss(t)
    };
    let point = Tree::Leaf(x);
    let d = Tree::Leaf(v);
    let op = hessian_operator_tree(model, point.clone())?;
    let j = jacobian_operator_tree(|p| Ok(Tree::Leaf(model(p)?)), point.clone())?;
    let Tree::Leaf(actual) = op.apply(&d)? else {
        unreachable!()
    };
    assert!(h.all_close(&actual, 1e-13, 1e-13, false)?);
    let Tree::Leaf(jv) = j.apply(&d)? else {
        unreachable!()
    };
    let Tree::Leaf(df) = directional_tree(|p| Ok(Tree::Leaf(model(p)?)), point, &[d])? else {
        unreachable!()
    };
    assert_eq!(jv.to_scalar::<f64>()?, df.to_scalar::<f64>()?);
    Ok(())
}

#[test]
fn products_scale_to_inputs_larger_than_the_dense_budget() -> Result<()> {
    let x = Tensor::ones(131072, rivet_core::DType::F64, &CPU)?;
    let energy = |t: &Tensor| t.square()?.sum_all();
    assert!(hessian(energy)(&x).is_err());
    let h = hessian_operator(energy, &x)?;
    assert_eq!(h.apply_one(&x)?.sum_all()?.to_scalar::<f64>()?, 262144.);
    Ok(())
}

#[test]
fn cached_pullback_accepts_a_seed_from_a_nonadjacent_ancestor() -> Result<()> {
    let x = scalar(2.)?;
    let (_, pb) = vjp(Tensor::square, &x)?;
    let f = |a: &Tensor| grad(|b| pb.apply(a)?.mul(b))(a);
    assert_eq!(grad(f)(&x)?.to_scalar::<f64>()?, 4.);
    Ok(())
}
