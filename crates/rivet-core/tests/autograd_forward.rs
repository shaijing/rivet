#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{self, Config, Tree, grad, jvp, linearize, linearize_many, vjp},
};
const CPU: Device = Device::Cpu;
fn scalar(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &CPU)
}

#[test]
fn transpose_identity_views_and_broadcast() -> Result<()> {
    let x = Tensor::arange(1f64, 7., &CPU)?.reshape([3, 2])?.t()?;
    let h = x.affine(0.125, -0.7)?;
    let a = Tensor::from_slice(&[1f64, -2., 3.], 3, &CPU)?;
    let f = |t: &Tensor| t.broadcast_mul(&a)?.sin()?.matmul(&t.t()?)?.mean(0);
    let (value, tangent) = jvp(f, &x, &h)?;
    let g = Tensor::from_slice(&[0.75f64, -1.5], 2, &CPU)?;
    let (y, pb) = vjp(f, &x)?;
    assert_eq!(value.to_vec::<f64>()?, y.to_vec::<f64>()?);
    let lhs = tangent.dot(&g)?.to_scalar::<f64>()?;
    let rhs = h.mul(&pb.apply(&g)?)?.sum_all()?.to_scalar::<f64>()?;
    assert!((lhs - rhs).abs() < 1e-12);
    for step in [1e-5, 1e-6] {
        let delta = h.mul_scalar(step)?;
        let diff = f(&x.add(&delta)?)?
            .sub(&f(&x.sub(&delta)?)?)?
            .div_scalar(2. * step)?;
        assert!(diff.all_close(&tangent, 1e-5, 1e-7, false)?);
    }
    Ok(())
}

#[test]
fn outer_reverse_and_forward_agree() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 0., 2., 0.], 4, &CPU)?;
    let v = Tensor::from_slice(&[1f64, 2., 3., 4.], 4, &CPU)?;
    let f = |a: &Tensor| a.cumprod(0)?.sum_all();
    let (_, a) = jvp(grad(f), &x, &v)?;
    let b = grad(|z| Ok(jvp(f, z, &v)?.1))(&x)?;
    assert_eq!(a.to_vec::<f64>()?, b.to_vec::<f64>()?);
    let empty = Tensor::zeros([0, 2], DType::F64, &CPU)?;
    let (_, j) = jvp(|t| t.sum(0), &empty, &empty)?;
    assert_eq!(j.to_vec::<f64>()?, [0., 0.]);
    Ok(())
}

#[test]
fn shared_linearization_releases_storage_and_does_not_replay() -> Result<()> {
    let x = scalar(3.)?;
    let weak = x.weak_storage();
    let mut calls = 0;
    let (_, linear) = linearize(
        |a| {
            calls += 1;
            a.square()
        },
        &x,
    )?;
    assert_eq!(calls, 1);
    drop(x);
    assert!(weak.upgrade().is_some());
    assert!(
        linear
            .apply_one(&Tensor::ones(1, DType::F64, &CPU)?)
            .is_err()
    );
    std::thread::scope(|scope| {
        for i in 1..9 {
            let f = &linear;
            scope.spawn(move || {
                let result = f.apply_one(&scalar(i as f64).unwrap()).unwrap();
                assert_eq!(result.to_scalar::<f64>().unwrap(), 6. * i as f64);
            });
        }
    });
    drop(linear);
    assert!(weak.upgrade().is_none());
    let (_, push) = linearize_many(
        |a| Ok(vec![a[0].mul(&a[1])?, a[0].clone(), scalar(1.)?]),
        &[scalar(3.)?, scalar(2.)?],
    )?;
    let values = push.apply(&[scalar(2.)?, scalar(-1.)?])?;
    assert_eq!(
        values
            .iter()
            .map(|t| t.to_scalar::<f64>().unwrap())
            .collect::<Vec<_>>(),
        [1., 2., 0.]
    );
    Ok(())
}

fn model(t: &Tree) -> Result<Tensor> {
    let Tree::Map(items) = t else { panic!("map") };
    let Tree::List(data) = &items[0].1 else {
        panic!("list")
    };
    let [Tree::Leaf(a), Tree::Leaf(b), Tree::Leaf(_)] = &data[..] else {
        panic!("parameters")
    };
    let Tree::Static(Config::Float(scale)) = &items[1].1 else {
        panic!("config")
    };
    a.mul(b)?.mul_scalar(*scale)
}
fn params(x: Tensor, y: Tensor, scale: Config) -> Result<Tree> {
    Ok(Tree::Map(vec![
        (
            "weights".into(),
            Tree::List(vec![Tree::Leaf(x), Tree::Leaf(y), Tree::Leaf(scalar(9.)?)]),
        ),
        ("scale".into(), Tree::Static(scale)),
    ]))
}
fn values(t: Tree) -> Result<Vec<f64>> {
    let (xs, spec) = autograd::tree_flatten(t);
    assert_eq!(spec.paths().len(), xs.len());
    xs.iter().map(Tensor::to_scalar::<f64>).collect()
}

#[test]
fn parameter_paths_aliases_configuration_and_matrix_blocks() -> Result<()> {
    let x = scalar(3.)?;
    let p = params(x.clone(), x, Config::Float(2.))?;
    let direction = params(scalar(2.)?, scalar(1.)?, Config::None)?;
    let (leaves, spec) = autograd::tree_flatten(p.clone());
    assert_eq!(
        spec.paths(),
        [
            "$[\"weights\"][0]",
            "$[\"weights\"][1]",
            "$[\"weights\"][2]"
        ]
    );
    assert_eq!(spec.aliases(), [0, 0, 2]);
    assert_eq!(model(&spec.unflatten(&leaves)?)?.to_scalar::<f64>()?, 18.);
    assert!(spec.unflatten(&leaves[..2]).is_err());
    let gradient = autograd::grad_tree(model, p.clone())?;
    assert!(
        matches!(&gradient, Tree::Map(items) if matches!(items[1].1,Tree::Static(Config::None)))
    );
    assert_eq!(values(gradient)?, [6., 6., 0.]);
    let f = |a: &Tree| Ok(Tree::Tuple(vec![Tree::Leaf(model(a)?)]));
    let (_, pull) = autograd::vjp_tree(f, p.clone())?;
    assert!(pull.apply(&Tree::Leaf(scalar(1.)?)).is_err());
    assert_eq!(
        values(pull.apply(&Tree::Tuple(vec![Tree::Leaf(scalar(2.)?)]))?)?,
        [12., 12., 0.]
    );
    assert_eq!(
        values(autograd::jvp_tree(f, p.clone(), &direction)?.1)?,
        [18.]
    );
    assert_eq!(
        values(autograd::jacfwd_tree(f, p.clone(), 1)?)?,
        [6., 6., 0.]
    );
    assert_eq!(
        values(autograd::jacrev_tree(f, p.clone(), 2)?)?,
        [6., 6., 0.]
    );
    assert_eq!(
        values(autograd::hvp_tree(model, p.clone(), &direction)?)?,
        [2., 4., 0.]
    );
    assert_eq!(
        values(autograd::hessian_tree(model, p, 2, 72)?)?,
        [0., 2., 0., 2., 0., 0., 0., 0., 0.]
    );
    Ok(())
}
