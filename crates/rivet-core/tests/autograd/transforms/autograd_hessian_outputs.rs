#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{Config, Tree, grad, hessian, hessian_outputs, hessian_tree, tree_flatten},
};
use std::cell::Cell;

const CPU: Device = Device::Cpu;

#[test]
fn vector_hessian_keeps_output_axes_and_third_derivatives() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, -3.], 2, &CPU)?.require_grad()?;
    let calls = Cell::new(0);
    let h = hessian(|t| {
        calls.set(calls.get() + 1);
        let a = t.get(0)?;
        let b = t.get(1)?;
        Tensor::stack(&[&a.powf(3.)?, &a.mul(&b.square()?)?, &b.powf(4.)?], 0)
    });
    let blocks = h(&x)?;
    assert_eq!(calls.get(), 1);
    assert_eq!(blocks.dims(), [3, 2, 2]);
    assert_eq!(
        blocks.to_vec::<f64>()?,
        [12., 0., 0., 0., 0., -6., -6., 4., 0., 0., 0., 108.]
    );
    // Summing all entries gives 8a + 4b + 12b².
    let third = grad(|t| h(t)?.sum_all())(&x)?;
    assert_eq!(third.to_vec::<f64>()?, [8., -68.]);
    assert_eq!(calls.get(), 2);
    assert!(x.grad()?.is_none());
    Ok(())
}

#[test]
fn rectangular_mixed_blocks_and_exact_budget_across_all_outputs() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 0., -3., 0.], [2, 2], &CPU)?.narrow(1, 0, 1)?;
    let y = Tensor::from_slice(&[4f64, 5., 6.], 3, &CPU)?;
    let inputs = [x, y];
    let calls = Cell::new(0);
    let f = |p: &[Tensor]| {
        calls.set(calls.get() + 1);
        Ok(vec![
            p[0].square()?.broadcast_mul(&p[1])?,
            p[1].square()?.sum_all()?,
        ])
    };
    // Six matrix entries and one scalar, each with a 5 x 5 F64 Hessian.
    const BYTES: usize = 7 * 5 * 5 * size_of::<f64>();
    assert!(matches!(
        hessian_outputs(f, &inputs, 2, BYTES - 1),
        Err(Error::InvalidArgument { .. })
    ));
    assert_eq!(calls.get(), 1);
    for chunk in [1, 2, 7] {
        calls.set(0);
        let h = hessian_outputs(f, &inputs, chunk, BYTES)?;
        assert_eq!(calls.get(), 1);
        assert_eq!(h.len(), 2);
        let matrix = &h[0];
        assert_eq!(matrix[0][0].dims(), [2, 3, 2, 1, 2, 1]);
        assert_eq!(matrix[0][1].dims(), [2, 3, 2, 1, 3]);
        assert_eq!(matrix[1][0].dims(), [2, 3, 3, 2, 1]);
        assert_eq!(matrix[1][1].dims(), [2, 3, 3, 3]);
        let xx = matrix[0][0].to_vec::<f64>()?;
        let xy = matrix[0][1].to_vec::<f64>()?;
        let yx = matrix[1][0].to_vec::<f64>()?;
        assert_eq!(matrix[1][1].to_vec::<f64>()?, [0.; 54]);
        for (i, a) in [2., -3.].into_iter().enumerate() {
            for (j, b) in [4., 5., 6.].into_iter().enumerate() {
                let row = 3 * i + j;
                // f_ij = x_i² y_j. Each mixed block has one nonzero entry.
                for k in 0..4 {
                    assert_eq!(xx[4 * row + k], if k == 3 * i { 2. * b } else { 0. });
                }
                for k in 0..6 {
                    assert_eq!(xy[6 * row + k], if k == row { 2. * a } else { 0. });
                    assert_eq!(yx[6 * row + k], if k == 2 * j + i { 2. * a } else { 0. });
                }
            }
        }
        let scalar = &h[1];
        assert_eq!(scalar[0][0].to_vec::<f64>()?, [0.; 4]);
        assert_eq!(scalar[0][1].to_vec::<f64>()?, [0.; 6]);
        assert_eq!(scalar[1][0].to_vec::<f64>()?, [0.; 6]);
        assert_eq!(scalar[1][1].dims(), [3, 3]);
        assert_eq!(
            scalar[1][1].to_vec::<f64>()?,
            [2., 0., 0., 0., 2., 0., 0., 0., 2.]
        );
    }
    Ok(())
}

#[test]
fn empty_output_axes_need_no_result_bytes() -> Result<()> {
    let x = Tensor::ones([2, 3], DType::F32, &CPU)?;
    let h = hessian_outputs(
        |p| Ok(vec![p[0].narrow(1, 0, 0)?.reshape([2, 0, 3])?]),
        &[x],
        1,
        0,
    )?;
    let block = &h[0][0][0];
    assert_eq!(block.dims(), [2, 0, 3, 2, 3, 2, 3]);
    assert_eq!(block.dtype(), DType::F32);
    assert_eq!(block.elem_count(), 0);
    Ok(())
}

#[test]
fn output_tree_wraps_two_independent_input_trees() -> Result<()> {
    let t = Tensor::full(2f64, (), &CPU)?;
    let params = Tree::List(vec![
        Tree::Leaf(t.clone()),
        Tree::Leaf(t),
        Tree::Static(Config::Bool(true)),
    ]);
    let calls = Cell::new(0);
    let result = hessian_tree(
        |tree| {
            calls.set(calls.get() + 1);
            let Tree::List(xs) = tree else { unreachable!() };
            let [
                Tree::Leaf(a),
                Tree::Leaf(b),
                Tree::Static(Config::Bool(true)),
            ] = &xs[..]
            else {
                panic!("expected two scalar parameters and their static flag")
            };
            let vector = Tensor::stack(&[&a.square()?, &a.mul(b)?], 0)?;
            Ok(Tree::Map(vec![
                (
                    "pair".into(),
                    Tree::Tuple(vec![Tree::Leaf(vector), Tree::Static(Config::Integer(7))]),
                ),
                ("loss".into(), Tree::Leaf(b.powf(3.)?)),
            ]))
        },
        params,
        1,
        3 * 4 * size_of::<f64>(),
    )?;
    assert_eq!(calls.get(), 1);
    let Tree::Map(entries) = &result else {
        panic!("expected output map")
    };
    let Tree::Tuple(pair) = &entries[0].1 else {
        panic!("expected nested tuple")
    };
    assert!(matches!(pair[1], Tree::Static(Config::None)));
    let Tree::List(rows) = &pair[0] else {
        panic!("expected row tree")
    };
    assert!(matches!(rows[2], Tree::Static(Config::None)));
    let Tree::List(cols) = &rows[0] else {
        panic!("expected column tree")
    };
    assert!(matches!(cols[2], Tree::Static(Config::None)));
    let (leaves, spec) = tree_flatten(result);
    assert_eq!(
        spec.paths(),
        [
            r#"$["pair"][0][0][0]"#,
            r#"$["pair"][0][0][1]"#,
            r#"$["pair"][0][1][0]"#,
            r#"$["pair"][0][1][1]"#,
            r#"$["loss"][0][0]"#,
            r#"$["loss"][0][1]"#,
            r#"$["loss"][1][0]"#,
            r#"$["loss"][1][1]"#,
        ]
    );
    for (block, expected) in leaves[..4]
        .iter()
        .zip([[2., 0.], [0., 1.], [0., 1.], [0., 0.]])
    {
        assert_eq!(block.dims(), [2]);
        assert_eq!(block.to_vec::<f64>()?, expected);
    }
    for (block, expected) in leaves[4..].iter().zip([0., 0., 0., 12.]) {
        assert_eq!(block.to_scalar::<f64>()?, expected);
    }
    Ok(())
}
