#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{grad, jvp, vjp},
};
const CPU: Device = Device::Cpu;

#[test]
fn triangular_storage_maps_directions_and_cotangents() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let matrix = |a: &[f64]| Tensor::from_slice(a, (2, 2), &CPU)?.to_dtype(dtype);
        for upper in [false, true] {
            let orient = |a: Tensor| if upper { a.t() } else { Ok(a) };
            let a = orient(matrix(&[4., f64::NAN, 2., 10.])?)?;
            let d = orient(matrix(&[4., f64::NAN, 3., 8.])?)?;
            let g = orient(matrix(&[2., f64::NAN, 4., 6.])?)?;
            let f = |x: &Tensor| x.cholesky(upper);
            let (l, dl) = jvp(f, &a, &d)?;
            let (_, pb) = vjp(f, &a)?;
            for (result, expected) in [
                (l.clone(), [2., 0., 1., 3.]),
                (dl, [1., 0., 1., 1.]),
                (pb.apply(&g)?, [0.25, 0., 1., 1.]),
            ] {
                assert!(orient(result)?.all_close(&matrix(&expected)?, 1e-6, 1e-6, false)?)
            }
            let b = Tensor::from_slice(&[6., 12.], 2, &CPU)?.to_dtype(dtype)?;
            let x = l.cholesky_solve(&b, upper, true)?;
            assert!(x.all_close(&b.ones_like()?, 1e-6, 1e-6, false)?);
            let rhs = b.unsqueeze(1)?.broadcast_as([3, 2, 2])?;
            let sol = l.cholesky_solve(&rhs, upper, false)?;
            assert_eq!(sol.dims(), [3, 2, 2]);
            assert!(sol.all_close(&rhs.ones_like()?, 1e-6, 1e-6, false)?);
        }
    }
    Ok(())
}

#[test]
fn higher_derivative_failure_location_and_zero_extents() -> Result<()> {
    let a = Tensor::full(4f64, [1, 1], &CPU)?;
    let second = grad(|x| grad(|z| z.cholesky(false)?.sum_all())(x)?.sum_all());
    assert_eq!(second(&a)?.to_vec::<f64>()?, [-1. / 32.]);
    let bad = Tensor::from_slice(&[1., 0., 0., 1., 4., 0., 2., 1.], [2, 2, 2], &CPU)?;
    assert!(matches!(
        bad.cholesky(false),
        Err(Error::NotPositiveDefinite { batch: 1, index: 1 })
    ));
    for shape in [[0, 2, 2], [3, 0, 0]] {
        let x = Tensor::zeros(shape, DType::F64, &CPU)?;
        assert_eq!(x.cholesky(false)?.dims(), shape);
        assert_eq!(grad(|z| z.cholesky(false)?.sum_all())(&x)?.dims(), shape);
    }
    Ok(())
}
