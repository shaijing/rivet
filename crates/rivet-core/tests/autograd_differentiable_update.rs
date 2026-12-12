#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Result, Tensor,
    autograd::{Tree, grad_tree, hessian_tree, jacfwd_tree, jacrev_tree, tree_flatten},
};

fn weights(t: &Tree) -> (&Tensor, &Tensor) {
    let Tree::Tuple(items) = t else {
        panic!("parameters")
    };
    let [Tree::Leaf(w), Tree::Leaf(b)] = items.as_slice() else {
        panic!("weights and bias")
    };
    (w, b)
}

// Fit the weight and shared bias once. The target is captured by the
// training objective, but remains differentiable to the outer transform.
fn prediction(t: &Tree) -> Result<Tensor> {
    let Tree::Tuple(items) = t else {
        panic!("outer arguments")
    };
    let [initial, Tree::Leaf(rate), Tree::Leaf(target)] = items.as_slice() else {
        panic!("initial, rate, target")
    };
    let gradient = grad_tree(
        |p| {
            let (w, b) = weights(p);
            w.broadcast_add(b)?
                .sub(target)?
                .square()?
                .sum_all()?
                .mul_scalar(0.5f64)
        },
        initial.clone(),
    )?;
    let (w, b) = weights(initial);
    let (dw, db) = weights(&gradient);
    let next_w = w.sub(&dw.broadcast_mul(rate)?)?;
    let next_b = b.sub(&db.mul(rate)?)?;
    next_w.broadcast_add(&next_b)
}

fn objective(t: &Tree) -> Result<Tensor> {
    prediction(t)?.square()?.sum_all()?.mul_scalar(0.5f64)
}

#[test]
fn differentiate_through_update_and_captured_target() -> Result<()> {
    let cpu = &Device::Cpu;
    let state = Tree::Tuple(vec![
        Tree::Tuple(vec![
            Tensor::from_slice(&[2f64, -1.], 2, cpu)?.into(),
            Tensor::full(0.5f64, (), cpu)?.into(),
        ]),
        Tensor::full(0.25f64, (), cpu)?.into(),
        Tensor::from_slice(&[-1f64, 0.5], 2, cpu)?.into(),
    ]);
    // With s=w+b and K=I+11ᵀ, the prediction is z=s-rate*K*(s-target).
    // Columns follow w[0], w[1], b, rate, target[0], target[1].
    let z = [1., -0.875];
    let j = [
        [0.5, -0.25, 0.25, -6., 0.5, 0.25],
        [-0.25, 0.5, 0.25, -1.5, 0.25, 0.5],
    ];
    // Only mixed derivatives involving rate survive in each output.
    let mixed = [[-2., -1., -3., 0., 2., 1.], [-1., -2., -3., 0., 1., 2.]];
    assert_eq!(prediction(&state)?.to_vec::<f64>()?, z);
    let mapping = |t: &Tree| prediction(t).map(Tree::Leaf);
    let grad = tree_flatten(grad_tree(objective, state.clone())?).0;
    let hess = tree_flatten(hessian_tree(objective, state.clone(), 2, 36 * 8)?).0;
    let forward = tree_flatten(jacfwd_tree(mapping, state.clone(), 2)?).0;
    let reverse = tree_flatten(jacrev_tree(mapping, state, 1)?).0;
    assert_eq!(
        (grad.len(), hess.len(), forward.len(), reverse.len()),
        (4, 16, 4, 4)
    );

    let leaves = [
        (0..2, vec![2]),
        (2..3, vec![]),
        (3..4, vec![]),
        (4..6, vec![2]),
    ];
    for (a, (rows, shape)) in leaves.iter().enumerate() {
        let expected = j
            .iter()
            .flat_map(|row| row[rows.clone()].iter().copied())
            .collect::<Vec<_>>();
        for jac in [&forward, &reverse] {
            assert_eq!(jac[a].dims(), [&[2usize][..], shape.as_slice()].concat());
            assert_eq!(jac[a].to_vec::<f64>()?, expected);
        }
        assert_eq!(grad[a].dims(), shape.as_slice());
        let g = rows
            .clone()
            .map(|i| z[0] * j[0][i] + z[1] * j[1][i])
            .collect::<Vec<_>>();
        assert_eq!(grad[a].to_vec::<f64>()?, g);

        // Hessian of 1/2 ||z||² is JᵀJ + sum_k z_k Hessian(z_k).
        for (b, (cols, other)) in leaves.iter().enumerate() {
            let block = &hess[4 * a + b];
            assert_eq!(block.dims(), [shape.as_slice(), other.as_slice()].concat());
            let mut expected = vec![];
            for i in rows.clone() {
                for l in cols.clone() {
                    let mut value = 0.;
                    for k in 0..2 {
                        value += j[k][i] * j[k][l];
                        if i == 3 {
                            value += z[k] * mixed[k][l];
                        }
                        if l == 3 {
                            value += z[k] * mixed[k][i];
                        }
                    }
                    expected.push(value);
                }
            }
            assert_eq!(block.to_vec::<f64>()?, expected);
        }
    }
    Ok(())
}
