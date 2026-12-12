#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Result, Tensor,
    autograd::{Config, Tree, grad, grad_wrt, no_grad, sgd_step, sgd_step_many, sgd_step_tree},
};
fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}
#[test]
fn tree_update_preserves_slots_and_static_configuration() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2.], 2, &Device::Cpu)?.require_grad()?;
    x.sum_all()?.backward()?;
    let params = Tree::Tuple(vec![
        Tree::Leaf(x.clone()),
        Tree::Leaf(x.clone()),
        Tree::Static(Config::Integer(4)),
    ]);
    let g = Tree::Tuple(vec![
        Tree::Leaf(x.clone()),
        Tree::Leaf(x.affine(2., 0.)?),
        Tree::Static(Config::None),
    ]);
    let f = |lr: &Tensor| {
        let (p, v) = sgd_step_tree(params.clone(), &g, lr, None, None, None)?;
        let (Tree::Tuple(p), Tree::Tuple(v)) = (p, v) else {
            unreachable!()
        };
        let [
            Tree::Leaf(a),
            Tree::Leaf(b),
            Tree::Static(Config::Integer(4)),
        ] = p.as_slice()
        else {
            unreachable!()
        };
        assert!(matches!(v[2], Tree::Static(Config::None)));
        a.sum_all()?.add(&b.sum_all()?)
    };
    let lr = scalar(0.25)?;
    assert_eq!(f(&lr)?.detach().to_scalar::<f32>()?, 3.75);
    assert_eq!(grad(f)(&lr)?.to_scalar::<f64>()?, -9.);
    assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, [1., 1.]);
    assert!(sgd_step_many(std::slice::from_ref(&x), &[], &lr, None, None, None).is_err());
    let (p, v) = no_grad(|| sgd_step(&x, &x, &lr, None, None, None))?;
    assert!(!p.requires_grad() && !v.requires_grad());
    Ok(())
}

#[test]
fn zero_hyperparameters_remain_differentiable() -> Result<()> {
    let f = grad_wrt(
        |a| {
            let (p, v) = sgd_step(
                &scalar(2.)?,
                &scalar(3.)?,
                &a[0],
                Some(&scalar(5.)?),
                Some(&a[1]),
                Some(&a[2]),
            )?;
            p.add(&v)
        },
        [0, 1, 2],
    )?;
    let g = f(&vec![scalar(0.)?; 3])?;
    for (a, e) in g.iter().zip([-3., 5., 2.]) {
        assert_eq!(a.to_scalar::<f64>()?, e);
    }
    Ok(())
}
