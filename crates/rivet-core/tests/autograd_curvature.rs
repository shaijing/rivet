#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{
        FisherMetric, SparsityPattern, fisher_operator, fisher_vector_product,
        gauss_newton_operator, gauss_newton_product, grad, grad_wrt, sparse_hessian,
        sparse_jacobian,
    },
};
use std::cell::Cell;

const CPU: Device = Device::Cpu;
fn vec(x: &[f64]) -> Result<Tensor> {
    Tensor::from_slice(x, x.len(), &CPU)
}
fn check(t: &Tensor, expected: &[f64]) -> Result<()> {
    let actual = t.to_dtype(DType::F64)?.to_vec::<f64>()?;
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 2e-6 * (1. + b.abs()), "{a} vs {b}")
    }
    Ok(())
}

#[test]
fn analytic_metric_products_and_repeated_application() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = vec(&[1., 2.])?.to_dtype(dtype)?;
        let v = vec(&[3., -1.])?.to_dtype(dtype)?;
        let a = Tensor::from_slice(&[1., 2., -1., 1., 2., 0.], (3, 2), &CPU)?.to_dtype(dtype)?;
        let residual = |p: &Tensor| a.matmul(p);
        // Jv = (1,-4,6), so J^T Jv = (17,-2).
        let counter = Cell::new(0);
        let op = gauss_newton_operator(
            |p| {
                counter.set(counter.get() + 1);
                residual(p)
            },
            &x,
        )?;
        check(&op.apply(&v)?, &[17., -2.])?;
        check(&op.apply(&v.neg()?)?, &[-17., 2.])?;
        assert_eq!(counter.get(), 1);
        check(&gauss_newton_product(residual, &x, &v)?, &[17., -2.])?;
        let fisher = fisher_operator(residual, &x, FisherMetric::Empirical)?;
        check(&fisher.apply(&v)?, &[17. / 3., -2. / 3.])?;
        let uniform = vec(&[0., 0.])?.to_dtype(dtype)?;
        // For equal logits P=diag(p)-p p^T projects out the mean.
        check(
            &fisher_vector_product(residual, &uniform, &v, FisherMetric::Categorical)?,
            &[5., -5. / 3.],
        )?;
        assert!(fisher.apply(&v.sum_all()?).is_err());
    }
    Ok(())
}

#[test]
fn parameter_direction_and_sparse_value_derivatives() -> Result<()> {
    let x = vec(&[2., 3.])?;
    let v = vec(&[1., 2.])?;
    let both = grad_wrt(
        |a| gauss_newton_product(Tensor::square, &a[0], &a[1])?.sum_all(),
        [0, 1],
    )?(&[x.clone(), v])?;
    check(&both[0], &[16., 48.])?;
    check(&both[1], &[16., 36.])?;
    let pattern = SparsityPattern::diagonal(2)?;
    let loss = |a: &Tensor| a.square()?.mul(a)?.sum_all();
    let third = grad(|a| {
        sparse_hessian(loss, a, Some(&pattern), true)?
            .values()
            .sum_all()
    })(&x)?;
    check(&third, &[6., 6.])?;
    Ok(())
}

#[test]
fn csr_orientation_recovery_and_verification() -> Result<()> {
    let a = Tensor::from_slice(&[2., 0., -1., 0., 0., 3., 0., 4.], (2, 4), &CPU)?;
    let x = vec(&[1., 2., 3., 4.])?;
    let f = |t: &Tensor| a.matmul(t);
    let pattern = SparsityPattern::new(2, 4, vec![0, 2, 4], vec![0, 2, 1, 3])?;
    assert_eq!(pattern.colors(), 1);
    for (support, probes) in [(None, 2), (Some(&pattern), 3)] {
        let j = sparse_jacobian(f, &x, support, true)?;
        assert_eq!(j.sweeps(), probes);
        assert_eq!(j.nnz(), 4);
        assert_eq!(j.pattern().columns(), pattern.columns());
        assert_eq!(j.pattern().row_ptr(), pattern.row_ptr());
        check(j.values(), &[2., -1., 3., 4.])?;
        assert!(j.to_dense(63).is_err());
        assert!(j.to_dense(64)?.all_close(&a, 0., 0., false)?);
        check(&j.matvec(&x)?, &[-1., 22.])?;
        check(
            &j.transpose_matvec(&vec(&[3., -2.])?)?,
            &[6., -6., -3., -8.],
        )?;
    }
    let bad = SparsityPattern::new(2, 4, vec![0, 1, 1], vec![2])?;
    assert!(sparse_jacobian(f, &x, Some(&bad), true).is_err());
    assert!(SparsityPattern::new(2, 4, vec![0, 2, 2], vec![2, 2]).is_err());
    assert!(SparsityPattern::new(2, 4, vec![0, 2, 1], vec![0]).is_err());
    assert!(SparsityPattern::new(2, 4, vec![0, 1, 1], vec![4]).is_err());
    assert!(SparsityPattern::diagonal(usize::MAX).is_err());
    Ok(())
}

#[test]
fn diagonal_sweep_uses_one_direction_even_for_large_shapes() -> Result<()> {
    for n in [0, 1, 131072] {
        let x = Tensor::ones(n, DType::F64, &CPU)?;
        let pattern = SparsityPattern::diagonal(n)?;
        let h = sparse_hessian(|t| t.square()?.sum_all(), &x, Some(&pattern), false)?;
        assert_eq!(h.shape(), (n, n));
        assert_eq!(h.sweeps(), usize::from(n != 0));
        assert_eq!(h.nnz(), n);
        assert_eq!(h.values().sum_all()?.to_scalar::<f64>()?, 2. * n as f64);
        if n > 1 {
            assert!(h.to_dense(1 << 30).is_err())
        }
    }
    Ok(())
}
