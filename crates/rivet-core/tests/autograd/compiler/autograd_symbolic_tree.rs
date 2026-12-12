#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{
        Config, Tangent, Tree, TreeSymbolicLinearization, grad, jvp_symbolic_tree,
        linearize_symbolic_tree,
    },
};
use std::cell::Cell;

const CPU: Device = Device::Cpu;

fn input<T>(a: T, b: T, ids: T, config: Config) -> Tree<T> {
    Tree::Map(vec![
        (
            "weights".into(),
            Tree::List(vec![Tree::Leaf(a), Tree::Leaf(b)]),
        ),
        ("ids".into(), Tree::Leaf(ids)),
        ("config".into(), Tree::Static(config)),
    ])
}

fn output<T>(loss: T, constant: T, ids: T, config: Config) -> Tree<T> {
    Tree::Tuple(vec![
        Tree::Leaf(loss),
        Tree::List(vec![Tree::Leaf(constant), Tree::Leaf(ids)]),
        Tree::Static(config),
    ])
}

fn primals() -> Result<Tree> {
    let x = Tensor::from_slice(&[2f64, 3.], 2, &CPU)?;
    let ids = Tensor::from_slice(&[1i64, 1, 0], 3, &CPU)?;
    Ok(input(x.clone(), x, ids, Config::Bool(true)))
}

fn model(params: &Tree) -> Result<Tree> {
    let Tree::Map(fields) = params else {
        panic!("expected parameters")
    };
    let Tree::List(weights) = &fields[0].1 else {
        panic!("expected weights")
    };
    let (Tree::Leaf(x), Tree::Leaf(ids)) = (&weights[0], &fields[1].1) else {
        panic!("expected tensors")
    };
    assert!(matches!(fields[2].1, Tree::Static(Config::Bool(true))));
    let loss = x.index_select(ids, 0)?.square()?.sum_all()?;
    Ok(output(
        loss,
        Tensor::full(42f64, (), &CPU)?,
        ids.clone(),
        Config::Integer(7),
    ))
}

fn action(tree: &Tree<Tangent>) -> &Tangent {
    let Tree::Tuple(fields) = tree else {
        panic!("expected tuple")
    };
    let [
        Tree::Leaf(loss),
        Tree::List(extra),
        Tree::Static(Config::None),
    ] = &fields[..]
    else {
        panic!("expected cleared output config")
    };
    assert!(matches!(
        &extra[..],
        [Tree::Leaf(Tangent::Zero), Tree::Leaf(Tangent::NoTangent)]
    ));
    loss
}

fn cotangent(tree: &Tree<Tangent>) -> &Tangent {
    let Tree::Map(fields) = tree else {
        panic!("expected parameters")
    };
    assert_eq!(
        fields.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
        ["weights", "ids", "config"]
    );
    assert!(matches!(fields[1].1, Tree::Leaf(Tangent::NoTangent)));
    assert!(matches!(fields[2].1, Tree::Static(Config::None)));
    let Tree::List(weights) = &fields[0].1 else {
        panic!("expected weights")
    };
    let [Tree::Leaf(g), Tree::Leaf(Tangent::Unused)] = &weights[..] else {
        panic!("the second alias was never used")
    };
    g
}

#[test]
fn mixed_tree_preserves_static_values_and_distinguishes_aliases() -> Result<()> {
    let calls = Cell::new(0);
    let (y, linear): (_, TreeSymbolicLinearization) = linearize_symbolic_tree(
        |tree| {
            calls.set(calls.get() + 1);
            model(tree)
        },
        primals()?,
    )?;
    let Tree::Tuple(fields) = y else {
        panic!("expected tuple")
    };
    let Tree::Leaf(loss) = &fields[0] else {
        panic!("expected loss")
    };
    assert_eq!(loss.to_scalar::<f64>()?, 22.);
    assert!(matches!(fields[2], Tree::Static(Config::Integer(7))));

    let d = Tangent::Value(Tensor::from_slice(&[5f64, 7.], 2, &CPU)?);
    let directions = input(d, Tangent::Unused, Tangent::NoTangent, Config::None);
    let seeds = output(
        Tangent::Value(Tensor::full(2f64, (), &CPU)?),
        Tangent::Zero,
        Tangent::NoTangent,
        Config::Integer(7),
    );
    let push = linear.apply(&directions)?;
    let pull = linear.transpose(&seeds)?;
    let (Tangent::Value(dy), Tangent::Value(dx)) = (action(&push), cotangent(&pull)) else {
        panic!("expected nonzero derivatives")
    };
    assert_eq!(dy.to_scalar::<f64>()?, 104.);
    assert_eq!(dx.to_vec::<f64>()?, [8., 24.]);
    let zero = input(
        Tangent::Zero,
        Tangent::Zero,
        Tangent::NoTangent,
        Config::Bool(true),
    );
    let zero_seeds = output(
        Tangent::Zero,
        Tangent::Zero,
        Tangent::NoTangent,
        Config::None,
    );
    assert!(matches!(action(&linear.apply(&zero)?), Tangent::Zero));
    assert!(matches!(
        cotangent(&linear.transpose(&zero_seeds)?),
        Tangent::Zero
    ));
    assert_eq!(calls.get(), 1);
    Ok(())
}

#[test]
fn malformed_directions_and_seeds_do_not_poison_the_next_call() -> Result<()> {
    let (_, linear) = linearize_symbolic_tree(model, primals()?)?;
    let valid = input(
        Tangent::Unused,
        Tangent::Zero,
        Tangent::NoTangent,
        Config::None,
    );
    let mut reordered = valid.clone();
    let Tree::Map(items) = &mut reordered else {
        unreachable!()
    };
    items.swap(0, 1);
    assert!(linear.apply(&reordered).is_err());
    for bad in [
        input(Tangent::Zero, Tangent::Zero, Tangent::Zero, Config::None),
        input(
            Tangent::NoTangent,
            Tangent::Zero,
            Tangent::NoTangent,
            Config::None,
        ),
        input(
            Tangent::Zero,
            Tangent::Zero,
            Tangent::NoTangent,
            Config::Bool(false),
        ),
        input(
            Tangent::Value(Tensor::full(1f64, (), &CPU)?),
            Tangent::Zero,
            Tangent::NoTangent,
            Config::None,
        ),
    ] {
        assert!(linear.apply(&bad).is_err());
    }
    assert!(linear.transpose(&valid).is_err());
    assert!(
        linear
            .transpose(&output(
                Tangent::Zero,
                Tangent::Zero,
                Tangent::Zero,
                Config::None
            ))
            .is_err()
    );
    assert!(matches!(action(&linear.apply(&valid)?), Tangent::Zero));
    Ok(())
}

#[test]
fn symbolic_tree_jvp_keeps_primal_and_direction_dependencies() -> Result<()> {
    let df = grad(|t| {
        let direction = Tree::Leaf(Tangent::Value(t.clone()));
        let (_, dy) = jvp_symbolic_tree(
            |tree| {
                let Tree::Leaf(x) = tree else { unreachable!() };
                Ok(Tree::Leaf(x.square()?))
            },
            Tree::Leaf(t.clone()),
            &direction,
        )?;
        let Tree::Leaf(Tangent::Value(value)) = dy else {
            panic!("expected tangent tensor")
        };
        Ok(value)
    });
    // J(t²) applied to t is 2t².
    assert_eq!(df(&Tensor::full(3f64, (), &CPU)?)?.to_scalar::<f64>()?, 12.);
    Ok(())
}
