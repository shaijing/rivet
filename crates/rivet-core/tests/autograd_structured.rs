#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, MatrixSide, Result, Tensor, TriangularOptions,
    autograd::{grad, grad_wrt, vjp, vjp_many},
};

const CPU: Device = Device::Cpu;

fn close(actual: &Tensor, expected: &[f64]) -> Result<()> {
    let values = actual.to_vec::<f64>()?;
    assert_eq!(values.len(), expected.len());
    for (a, b) in values.iter().zip(expected) {
        assert!((a - b).abs() < 1e-13, "{a} != {b}");
    }
    Ok(())
}

#[test]
fn triangular_solve_uses_the_solution_and_transposed_system() -> Result<()> {
    let a = Tensor::from_slice(&[2f64, f64::NAN, 1., 3.], [2, 2], &CPU)?;
    let b = Tensor::from_slice(&[4f64, 5.], 2, &CPU)?;
    let (out, pb) = vjp_many(
        |p| Ok(vec![p[0].triangular_solve(&p[1], false, false)?]),
        &[a.clone(), b.clone()],
    )?;
    close(&out[0], &[2., 1.])?;
    let grads = pb.apply(&[Tensor::ones(2, DType::F64, &CPU)?])?;
    close(&grads[0], &[-2. / 3., 0., -2. / 3., -1. / 3.])?;
    close(&grads[1], &[1. / 3., 1. / 3.])?;
    let db = grad_wrt(
        |p| p[0].triangular_solve(&p[1], false, false)?.sum_all(),
        [1],
    )?;
    let mixed = grad_wrt(|p| db(p)?[0].sum_all(), [0])?;
    close(&mixed(&[a, b])?[0], &[-1. / 6., 0., -1. / 6., -1. / 18.])?;
    Ok(())
}

#[test]
fn unit_diagonal_and_unused_half_receive_exact_zero() -> Result<()> {
    let a = Tensor::from_slice(&[f64::NAN, 2., f64::NAN, f64::NAN], [2, 2], &CPU)?;
    let x = Tensor::from_slice(&[3f64, 4.], 2, &CPU)?;
    close(
        &grad(|t| t.triangular_mv(&x, true, true)?.sum_all())(&a)?,
        &[0., 4., 0., 0.],
    )?;
    let b = x.unsqueeze(0)?;
    let options = TriangularOptions {
        upper: true,
        unit_diagonal: true,
        side: MatrixSide::Right,
        transpose: true,
    };
    close(
        &grad(|t| t.triangular_matmul_with_options(&b, options)?.sum_all())(&a)?,
        &[0., 4., 0., 0.],
    )?;
    close(
        &grad(|t| t.triangular_solve_with_options(&b, options)?.sum_all())(&a)?,
        &[0., -4., 0., 0.],
    )?;
    close(
        &grad(|t| t.triangular_matmul(&x.unsqueeze(1)?, true, true)?.sum_all())(&a)?,
        &[0., 4., 0., 0.],
    )?;
    Ok(())
}

#[test]
fn symmetric_matrix_gradients_combine_both_off_diagonal_terms() -> Result<()> {
    let a = Tensor::from_slice(&[2f64, f64::NAN, 1., 3.], [2, 2], &CPU)?;
    let x = Tensor::from_slice(&[4f64, 5.], 2, &CPU)?;
    close(
        &grad(|t| t.symmetric_mv(&x, false)?.sum_all())(&a)?,
        &[4., 0., 9., 5.],
    )?;
    close(
        &grad(|t| t.symmetric_matmul(&x.unsqueeze(1)?, false)?.sum_all())(&a)?,
        &[4., 0., 9., 5.],
    )?;
    let (_, pb) = vjp(
        |t| a.symmetric_matmul_with_side(t, false, MatrixSide::Right),
        &x.unsqueeze(0)?,
    )?;
    close(
        &pb.apply(&Tensor::ones([1, 2], DType::F64, &CPU)?)?,
        &[3., 4.],
    )?;
    Ok(())
}

#[test]
fn broadcast_batch_vector_aliases_and_singular_matrices() -> Result<()> {
    let a = Tensor::from_slice(&[1f64, 0., 0., 1.], [2, 2], &CPU)?;
    let x = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 2], &CPU)?;
    let options = TriangularOptions::default();
    let da = grad(|t| t.batch_triangular_solve_vector(&x, options)?.sum_all())(&a)?;
    close(&da, &[-4., 0., -4., -6.])?;
    let empty = Tensor::zeros([0, 2, 1], DType::F64, &CPU)?;
    close(
        &grad(|t| t.batch_triangular_solve(&empty, options)?.sum_all())(&a)?,
        &[0.; 4],
    )?;
    let singular = Tensor::from_slice(&[1f64, 0., 0., 0.], [2, 2], &CPU)?.require_grad()?;
    assert!(matches!(
        singular.triangular_solve(&x, false, false),
        Err(Error::SingularMatrix { index: 1 })
    ));
    assert!(matches!(
        singular.batch_triangular_solve(&x, options),
        Err(Error::BatchedSingularMatrix { batch: 0, index: 1 })
    ));
    assert!(singular.grad()?.is_none());
    Ok(())
}

#[test]
fn covariance_and_cross_support_second_derivatives() -> Result<()> {
    let a = Tensor::from_slice(&[1f64, 2., 3.], 3, &CPU)?;
    let b = Tensor::from_slice(&[4f64, 5., 6.], 3, &CPU)?;
    let first = grad_wrt(|p| p[0].cross(&p[1], 0)?.sum_all(), [0, 1])?;
    let args = [a.clone(), b];
    let gradients = first(&args)?;
    close(&gradients[0], &[-1., 2., -1.])?;
    close(&gradients[1], &[1., -2., 1.])?;
    let d = grad_wrt(|p| first(p)?[0].dot(&a), [1])?;
    close(&d(&args)?[0], &[1., -2., 1.])?;
    let scalar = grad(|x| x.cov(0, 1))(&a)?;
    close(&scalar, &[-1., 0., 1.])?;
    let x = Tensor::from_slice(&[1f32, 3., 5., 2., 2., 2.], [2, 3], &CPU)?;
    let df = grad(|t| t.cov(1, 1)?.sum_all());
    assert_eq!(df(&x)?.to_vec::<f32>()?, [-2., 0., 2., -2., 0., 2.]);
    assert_eq!(
        grad(|t| df(t)?.mul(&x)?.sum_all())(&x)?.to_vec::<f32>()?,
        [-2., 0., 2., -2., 0., 2.]
    );
    Ok(())
}
