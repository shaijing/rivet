#![cfg(feature = "autograd")]

use rivet_core::{
    Device, MatrixSide, Result, Tensor, TriangularOptions,
    autograd::{grad, jvp, linearize_many},
};

const CPU: Device = Device::Cpu;

fn direct(
    f: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    directions: &[Tensor],
) -> Result<Tensor> {
    let (_, linear) = linearize_many(|xs| Ok(vec![f(xs)?]), inputs)?;
    let (mut outputs, stats) = linear.apply_with_stats(directions)?;
    assert!(stats.direct > 0);
    assert!(stats.local_transposes.is_empty(), "{stats:?}");
    assert_eq!(stats.basis_rows, 0);
    Ok(outputs.remove(0))
}

#[test]
fn gram_mirrors_only_selected_addend_and_has_two_product_terms() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], [3, 2], &CPU)?;
    let c = Tensor::from_slice(&[1f64, 2., f64::NAN, 3.], [2, 2], &CPU)?;
    let inputs = [x.clone(), c.clone()];
    let d = direct(
        |p| p[1].gram_update(&p[0], true, 2., -1., true),
        &inputs,
        &[x.ones_like()?, c.clone()],
    )?;
    // d^T x + x^T d = [[18,21],[21,24]].
    assert_eq!(d.to_vec::<f64>()?, [35., 40., 40., 45.]);
    let d = direct(
        |p| p[1].gram_update(&p[0], true, 0., -1., true),
        &inputs,
        &[x.full_like(f64::NAN)?, c],
    )?;
    assert_eq!(d.to_vec::<f64>()?, [-1., -2., -2., -3.]);
    let mixed = grad(|t| jvp(|v| v.gram(true), t, &x.ones_like()?)?.1.sum_all())(&x)?;
    assert_eq!(mixed.to_vec::<f64>()?, [4.; 6]);
    Ok(())
}

#[test]
fn broadcast_batches_reduce_or_squeeze_the_column() -> Result<()> {
    let a = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 1, 2], &CPU)?;
    let b = Tensor::from_slice(&[1f64, 2.], [2, 1], &CPU)?;
    let c = Tensor::full(0f64, [1, 1], &CPU)?;
    let d = direct(
        |p| c.addbmm(&p[0], &p[1], 2., 0.),
        &[a.clone(), b.clone()],
        &[a.ones_like()?, b.ones_like()?],
    )?;
    assert_eq!(d.to_vec::<f64>()?, [32.]);
    let vector = b.squeeze(1)?;
    let d = direct(
        |p| p[0].batch_mv(&p[1], false),
        &[a.clone(), vector.clone()],
        &[a.ones_like()?, vector.ones_like()?],
    )?;
    assert_eq!(d.dims(), [2, 1]);
    assert_eq!(d.to_vec::<f64>()?, [6., 10.]);
    Ok(())
}

#[test]
fn triangular_direction_masks_storage_on_the_correct_side() -> Result<()> {
    let n = f64::NAN;
    let a = Tensor::from_slice(&[n, 2., n, n], [2, 2], &CPU)?;
    let d = Tensor::from_slice(&[n, 3., n, n], [2, 2], &CPU)?;
    let b = Tensor::from_slice(&[3f64, 4.], [1, 2], &CPU)?;
    let o = TriangularOptions {
        upper: true,
        unit_diagonal: true,
        transpose: true,
        side: MatrixSide::Right,
    };
    let inputs = [a, b.clone()];
    let directions = [d, b.ones_like()?];
    let product = direct(
        |p| p[0].triangular_matmul_with_options(&p[1], o),
        &inputs,
        &directions,
    )?;
    assert_eq!(product.to_vec::<f64>()?, [15., 1.]);
    let solution = direct(
        |p| p[0].triangular_solve_with_options(&p[1], o),
        &inputs,
        &directions,
    )?;
    assert_eq!(solution.to_vec::<f64>()?, [-13., 1.]);
    let solution = direct(
        |p| p[0].batch_triangular_solve_vector(&p[1], o),
        &inputs,
        &directions,
    )?;
    assert_eq!(solution.to_vec::<f64>()?, [-13., 1.]);
    Ok(())
}

#[test]
fn solve_preserves_solution_and_direction_histories() -> Result<()> {
    // d(1/t)[v] = -v/t^2. Both the matrix and the saved solution
    // depend on t, and a captured direction must remain differentiable.
    let a = Tensor::full(2f64, [1, 1], &CPU)?;
    let b = a.ones_like()?;
    let f = |x: &Tensor| x.triangular_solve(&b, false, false);
    let g = grad(|x| jvp(f, x, &b)?.1.sum_all());
    assert_eq!(g(&a)?.to_vec::<f64>()?, [0.25]);
    assert_eq!(grad(|x| g(x)?.sum_all())(&a)?.to_vec::<f64>()?, [-0.375]);
    assert_eq!(
        grad(|v| jvp(f, &a, v)?.1.sum_all())(&b)?.to_vec::<f64>()?,
        [-0.25]
    );
    Ok(())
}
