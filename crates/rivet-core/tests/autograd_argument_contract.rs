#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{
        Argnums, AutogradErrorKind, Config, Tangent, Tree, grad_wrt, linearize_symbolic_many,
        register_pytree_node, tree_flatten, unregister_pytree_node, value_and_grad_tree,
    },
};
use std::cell::Cell;

fn inputs() -> Result<(Tensor, Tensor)> {
    Ok((
        Tensor::from_slice(&[2f64, 3.], 2, &Device::Cpu)?.require_grad()?,
        Tensor::from_slice(&[1i64, 1, 0], 3, &Device::Cpu)?,
    ))
}

fn loss(x: &Tensor, ids: &Tensor, scale: f64, y: &Tensor) -> Result<Tensor> {
    x.index_select(ids, 0)?
        .square()?
        .sum_all()?
        .add(&y.sum_all()?.mul_scalar(scale)?)
}

#[test]
fn ordered_aliases_static_slot_and_auxiliary_only_input() -> Result<()> {
    let (x, ids) = inputs()?;
    x.sum_all()?.backward()?;
    let before = x.grad()?.unwrap();
    let calls = Cell::new(0);
    let scale = 3.;
    let args = vec![
        Some(x.clone()),
        Some(ids.clone()),
        None,
        Some(x.clone()),
        Some(x.clone()),
    ];
    let selected = Argnums::new([3, 0, 4])?;
    let ((value, (aux, indices)), grads) = selected
        .try_value_and_grad_with_aux(args, |slots| -> Result<_> {
            calls.set(calls.get() + 1);
            let [Some(a), Some(ids), None, Some(b), Some(unused)] = slots else {
                panic!("static gap changed")
            };
            Ok((loss(a, ids, scale, b)?, (unused.square()?, ids.clone())))
        })
        .unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(value.to_scalar::<f64>()?, 37.);
    assert_eq!(grads[0].to_vec1::<f64>()?, [3., 3.]);
    assert_eq!(grads[1].to_vec1::<f64>()?, [4., 12.]);
    assert_eq!(grads[2].to_vec1::<f64>()?, [0., 0.]);
    assert_eq!(aux.to_vec1::<f64>()?, [4., 9.]);
    assert!(!aux.requires_grad() && indices.same_storage(&ids));
    assert_eq!(x.grad()?.unwrap().id(), before.id());
    assert!(Argnums::new([0, 0]).is_err());
    assert!(Argnums::new([]).is_err());
    let selected_index = grad_wrt(|p| loss(&p[0], &p[1], scale, &p[0]), [1])?;
    assert!(
        matches!(selected_index(&[x, ids]), Err(Error::Autograd(e)) if e.kind == AutogradErrorKind::InvalidLeaf)
    );
    Ok(())
}

#[test]
fn symbolic_index_has_no_tangent_and_the_third_alias_is_unused() -> Result<()> {
    use Tangent::*;
    let (x, ids) = inputs()?;
    let (_, linear) = linearize_symbolic_many(
        |p| Ok(vec![loss(&p[0], &p[1], 3., &p[2])?]),
        &[x.clone(), ids, x.clone(), x.clone()],
    )?;
    let directions = [
        Value(x.ones_like()?),
        NoTangent,
        Value(x.ones_like()?),
        Zero,
    ];
    let [Value(dy)] = &linear.apply(&directions)?[..] else {
        panic!("expected a concrete direction")
    };
    assert_eq!(dy.to_scalar::<f64>()?, 22.);
    let seed = Tensor::full(1f64, (), &Device::Cpu)?;
    let [Value(dx), NoTangent, Value(dy), Unused] = &linear.transpose(&[Value(seed)])?[..] else {
        panic!("unexpected cotangent slots")
    };
    assert_eq!(dx.to_vec1::<f64>()?, [4., 12.]);
    assert_eq!(dy.to_vec1::<f64>()?, [3., 3.]);
    assert!(linear.apply(&[Zero, Zero, Zero, Zero]).is_err());
    Ok(())
}

#[test]
fn custom_tree_preserves_metadata_empty_children_and_alias_order() -> Result<()> {
    struct Bundle {
        label: String,
        fields: Vec<Tree>,
    }
    register_pytree_node::<Bundle>(
        |b| Ok((b.fields.clone(), Config::Text(b.label.clone()))),
        |meta, children| {
            let Config::Text(label) = meta else {
                panic!("missing label")
            };
            Ok(Bundle {
                label: label.clone(),
                fields: children.to_vec(),
            })
        },
    )?;
    let (x, ids) = inputs()?;
    let bundle = Tree::from_custom(&Bundle {
        label: "train".into(),
        fields: vec![
            Tree::Leaf(x.clone()),
            Tree::List(vec![]),
            Tree::Leaf(x),
            Tree::Static(Config::Float(3.)),
        ],
    })?;
    let (leaves, spec) = tree_flatten(bundle);
    assert_eq!(spec.aliases(), &[0, 0]);
    let (value, gradient) = value_and_grad_tree(
        |p| {
            let b: Bundle = p.to_custom()?;
            let [
                Tree::Leaf(x),
                Tree::List(empty),
                Tree::Leaf(y),
                Tree::Static(Config::Float(scale)),
            ] = b.fields.as_slice()
            else {
                panic!("incorrect tree")
            };
            assert!(empty.is_empty());
            loss(x, &ids, *scale, y)
        },
        spec.unflatten(&leaves)?,
    )?;
    unregister_pytree_node::<Bundle>()?;
    assert_eq!(value.to_scalar::<f64>()?, 37.);
    let result: Bundle = gradient.to_custom()?;
    assert_eq!(result.label, "train");
    let [
        Tree::Leaf(dx),
        Tree::List(empty),
        Tree::Leaf(dy),
        Tree::Static(Config::None),
    ] = result.fields.as_slice()
    else {
        panic!("incorrect gradient structure")
    };
    assert!(empty.is_empty());
    assert_eq!(dx.to_vec1::<f64>()?, [4., 12.]);
    assert_eq!(dy.to_vec1::<f64>()?, [3., 3.]);
    let (_, empty) = value_and_grad_tree(|_| Ok(value), Tree::Tuple(vec![]))?;
    assert!(matches!(empty, Tree::Tuple(xs) if xs.is_empty()));
    Ok(())
}
