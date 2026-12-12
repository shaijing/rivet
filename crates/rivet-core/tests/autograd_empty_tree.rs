#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Result, Tensor,
    autograd::{
        Tree, grad_tree, hessian_tree, hvp_tree, jacfwd_tree, jacrev_tree, jvp_tree,
        linearize_tree, vjp_tree,
    },
};
fn empty() -> Tree {
    Tree::Map(vec![("a".into(), Tree::List(vec![]))])
}
fn check_empty(result: Tree) {
    assert!(
        matches!(result,Tree::Map(m) if m.len()==1 && m[0].0=="a" && matches!(&m[0].1,Tree::List(xs) if xs.is_empty()))
    );
}
fn constant(_: &Tree) -> Result<Tensor> {
    Tensor::full(1f64, (), &Device::Cpu)
}
#[test]
fn no_inputs_has_a_unique_gradient_shape() -> Result<()> {
    let f = |t: &Tree| Ok(Tree::Leaf(constant(t)?));
    check_empty(grad_tree(constant, empty())?);
    check_empty(hessian_tree(constant, empty(), 2, 0)?);
    check_empty(jacrev_tree(f, empty(), 2)?);
    check_empty(jacfwd_tree(f, empty(), 2)?);
    check_empty(hvp_tree(constant, empty(), &empty())?);
    let (y, lin) = linearize_tree(f, empty())?;
    check_empty(lin.transpose(&y)?);
    let Tree::Leaf(zero) = lin.apply(&empty())? else {
        unreachable!()
    };
    assert_eq!(zero.to_scalar::<f64>()?, 0.);
    Ok(())
}
#[test]
fn empty_output_propagates_zero_and_validates_structure() -> Result<()> {
    let x = Tree::Leaf(constant(&empty())?);
    let f = |_: &Tree| Ok(empty());
    let (y, pull) = vjp_tree(f, x.clone())?;
    check_empty(y);
    assert!(pull.apply(&x).is_err());
    assert!(pull.apply_batched(&empty(), 1).is_err());
    let Tree::Leaf(g) = pull.apply(&empty())? else {
        unreachable!()
    };
    assert_eq!(g.to_scalar::<f64>()?, 0.);
    check_empty(hessian_tree(f, x.clone(), 1, 0)?);
    check_empty(jvp_tree(f, x.clone(), &x)?.1);
    check_empty(linearize_tree(f, empty())?.1.transpose(&empty())?);
    Ok(())
}
