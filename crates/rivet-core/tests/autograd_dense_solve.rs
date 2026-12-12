#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{grad, jvp_many, vjp_many},
};

const CPU: Device = Device::Cpu;

fn square(a: [f64; 4]) -> Result<Tensor> {
    Tensor::from_slice(&a, [2, 2], &CPU)
}

fn equal(t: &Tensor, data: &[f64]) -> Result<()> {
    let actual = t.to_dtype(DType::F64)?.to_vec::<f64>()?;
    assert_eq!(actual.len(), data.len());
    for (x, y) in actual.iter().zip(data) {
        assert!((x - y).abs() < 1e-6, "{x} vs {y}");
    }
    Ok(())
}

#[test]
fn pivoting_solve_and_inverse_have_consistent_tangents_and_cotangents() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let a = square([0., 1., 2., 3.])?.to_dtype(dtype)?.t()?;
        let b = Tensor::from_slice(&[4., 7.], 2, &CPU)?.to_dtype(dtype)?;
        let seed = Tensor::from_slice(&[1., -2.], 2, &CPU)?.to_dtype(dtype)?;
        let args = [a.clone(), b];
        let f = |p: &[Tensor]| Ok(vec![p[0].solve(&p[1])?]);
        let (values, dy) = jvp_many(f, &args, &[a.ones_like()?, seed.clone()])?;
        equal(&values[0], &[1., 2.])?;
        equal(&dy[0], &[-2., -1.])?;
        let (_, pb) = vjp_many(f, &args)?;
        let grads = pb.apply(&[seed])?;
        equal(&grads[0], &[2.5, 5., -1., -2.])?;
        equal(&grads[1], &[-2.5, 1.])?;
        equal(&a.inverse()?, &[-1.5, 1., 0.5, 0.])?;
        equal(&a.det()?, &[-2.])?;
        equal(&grad(Tensor::det)(&a)?, &[3., -1., -2., 0.])?;
        equal(
            &grad(|t| t.slogdet().map(|v| v.1))(&a)?,
            &[-1.5, 0.5, 1., 0.],
        )?;
    }
    Ok(())
}

#[test]
fn transposed_batch_restores_both_broadcast_axes() -> Result<()> {
    let a = Tensor::from_slice(&[0., 2., 1., 3., 4., 1., -1., 2.], [2, 1, 2, 2], &CPU)?;
    let b = Tensor::arange(1f64, 13., &CPU)?.reshape([1, 3, 2, 2])?;
    for vector in [false, true] {
        let b = if vector {
            b.get_on_dim(3, 0)?
        } else {
            b.clone()
        };
        let args = [a.clone(), b.clone()];
        let (y, pb) = vjp_many(
            |p| Ok(vec![p[0].solve_with_options(&p[1], true, vector)?]),
            &args,
        )?;
        let restored = if vector {
            a.batch_mv(&y[0], true)?
        } else {
            a.t()?.broadcast_matmul(&y[0])?
        };
        let rhs = b.broadcast_as(restored.shape())?;
        assert!(restored.all_close(&rhs, 1e-12, 1e-12, false)?);
        let grads = pb.apply(&[y[0].ones_like()?])?;
        assert_eq!(grads[0].dims(), a.dims());
        assert_eq!(grads[1].dims(), b.dims());
        let directions = [a.ones_like()?, b.ones_like()?];
        let (_, dy) = jvp_many(
            |p| Ok(vec![p[0].solve_with_options(&p[1], true, vector)?]),
            &args,
            &directions,
        )?;
        let lhs = dy[0].sum_all()?.to_scalar::<f64>()?;
        let rhs = grads[0]
            .sum_all()?
            .add(&grads[1].sum_all()?)?
            .to_scalar::<f64>()?;
        assert!((lhs - rhs).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn determinant_singular_minors_preserve_outer_dependencies() -> Result<()> {
    let a = square([1., 2., 2., 4.])?;
    assert!(matches!(
        a.inverse(),
        Err(Error::SingularMatrix { index: 1 })
    ));
    let (sign, log) = a.slogdet()?;
    assert_eq!(sign.to_scalar::<f64>()?, 0.);
    assert_eq!(log.to_scalar::<f64>()?, f64::NEG_INFINITY);
    let first = grad(Tensor::det);
    equal(&first(&a)?, &[4., -2., -2., 1.])?;
    let second = grad(|t| first(t)?.sum_all());
    equal(&second(&a)?, &[1., -1., -1., 1.])?;
    assert!(grad(|t| t.slogdet().map(|v| v.1))(&a).is_err());
    let batch = Tensor::stack(&[&square([0., 2., 1., 3.])?, &a], 0)?;
    assert!(matches!(
        batch.inverse(),
        Err(Error::BatchedSingularMatrix { batch: 1, index: 1 })
    ));
    Ok(())
}

#[test]
fn determinant_balances_large_exponents_and_empty_product() -> Result<()> {
    let x = Tensor::from_slice(&[1e200f64, 1e200, 1e-200, 1e-200], 4, &CPU)?.diag(0)?;
    equal(&x.det()?, &[1.])?;
    equal(&x.slogdet()?.1, &[0.])?;
    // A subnormal pivot can make the inverse overflow even when the
    // determinant and its cofactor matrix are both representable.
    let tiny = f64::from_bits(1);
    let diagonal = square([tiny, 0., 0., 1e300])?;
    let gradient = grad(Tensor::det)(&diagonal)?;
    assert_eq!(gradient.to_vec::<f64>()?, [1e300, 0., 0., tiny]);
    let empty = Tensor::zeros([2, 0, 0], DType::F64, &CPU)?;
    equal(&empty.det()?, &[1., 1.])?;
    equal(&empty.slogdet()?.1, &[0., 0.])?;
    assert_eq!(empty.inverse()?.dims(), [2, 0, 0]);
    let batch = Tensor::zeros([0, 2, 2], DType::F64, &CPU)?;
    assert_eq!(batch.det()?.dims(), [0]);
    assert_eq!(batch.solve(&square([1., 0., 0., 1.])?)?.dims(), [0, 2, 2]);
    assert!(Tensor::ones([2, 3], DType::F32, &CPU)?.inverse().is_err());
    assert!(Tensor::ones([2, 2], DType::I64, &CPU)?.det().is_err());
    Ok(())
}
