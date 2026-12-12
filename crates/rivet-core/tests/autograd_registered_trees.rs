#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{
        Config, Tree, grad_tree, hessian_tree, linearize_tree, register_pytree_node, tree_flatten,
        unregister_pytree_node,
    },
};
use std::sync::Arc;

struct Pair {
    x: Tensor,
    y: Tensor,
    label: String,
}
fn scalar(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &Device::Cpu)
}
fn pair(x: f64, y: f64, label: &str) -> Result<Tree> {
    Tree::from_custom(&Pair {
        x: scalar(x)?,
        y: scalar(y)?,
        label: label.into(),
    })
}
fn register(token: Arc<()>) -> Result<()> {
    register_pytree_node::<Pair>(
        move |p| {
            let _alive = &token;
            Ok((
                vec![Tree::Leaf(p.x.clone()), Tree::Leaf(p.y.clone())],
                Config::Text(p.label.clone()),
            ))
        },
        |meta, children| {
            let (Config::Text(label), [Tree::Leaf(x), Tree::Leaf(y)]) = (meta, children) else {
                return Err(Error::InvalidArgument {
                    op: "pair",
                    reason: "invalid structure",
                });
            };
            Ok(Pair {
                x: x.clone(),
                y: y.clone(),
                label: label.clone(),
            })
        },
    )
}
fn model(t: &Tree) -> Result<Tensor> {
    let Pair { x, y, .. } = t.to_custom()?;
    x.square()?.mul(&y)
}

#[test]
fn custom_trees_capture_structure_and_registration_lifetime() -> Result<()> {
    let token = Arc::new(());
    let weak = Arc::downgrade(&token);
    register(token)?;
    assert!(register(Arc::new(())).is_err());
    {
        let x = scalar(2.)?;
        let p = Tree::from_custom(&Pair {
            x: x.clone(),
            y: x,
            label: "model".into(),
        })?;
        let (leaves, spec) = tree_flatten(Tree::List(vec![p.clone(), Tree::Tuple(vec![])]));
        assert_eq!(spec.aliases(), &[0, 0]);
        assert_eq!(spec.paths(), ["$[0][0]", "$[0][1]"]);
        let Tree::List(parts) = spec.unflatten(&leaves)? else {
            unreachable!()
        };
        let dp: Pair = grad_tree(model, parts[0].clone())?.to_custom()?;
        assert_eq!(dp.label, "model");
        assert_eq!(dp.x.to_scalar::<f64>()?, 8.);
        assert_eq!(dp.y.to_scalar::<f64>()?, 4.);
        let Tree::Custom(h) = hessian_tree(model, p.clone(), 2, 32)? else {
            unreachable!()
        };
        let row: Pair = h.children[0].to_custom()?;
        assert_eq!(row.x.to_scalar::<f64>()?, 4.);
        assert_eq!(row.y.to_scalar::<f64>()?, 4.);
        let (_, lin) = linearize_tree(|t| Ok(Tree::Leaf(model(t)?)), p)?;
        assert!(lin.apply(&pair(1., 0., "wrong")?).is_err());
        let direction = pair(1., 0., "model")?;
        unregister_pytree_node::<Pair>()?;
        assert!(pair(1., 0., "model").is_err());
        register(Arc::new(()))?;
        assert!(lin.apply(&pair(1., 0., "model")?).is_err());
        unregister_pytree_node::<Pair>()?;
        let Tree::Leaf(result) = lin.apply(&direction)? else {
            unreachable!()
        };
        assert_eq!(result.to_scalar::<f64>()?, 8.);
        let adjoint: Pair = lin.transpose(&Tree::Leaf(scalar(2.)?))?.to_custom()?;
        assert_eq!(adjoint.x.to_scalar::<f64>()?, 16.);
        assert!(weak.upgrade().is_some());
    }
    assert!(weak.upgrade().is_none());
    assert!(unregister_pytree_node::<Pair>().is_err());
    Ok(())
}

#[test]
fn registration_callbacks_can_unregister_without_deadlock() -> Result<()> {
    struct Token;
    register_pytree_node::<Token>(
        |_| {
            unregister_pytree_node::<Token>()?;
            Ok((vec![], Config::None))
        },
        |_, _| Ok(Token),
    )?;
    let node = Tree::from_custom(&Token)?;
    let _: Token = node.to_custom()?;
    assert!(Tree::from_custom(&Token).is_err());
    Ok(())
}
