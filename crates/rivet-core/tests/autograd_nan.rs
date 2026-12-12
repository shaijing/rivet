#![cfg(feature = "autograd")]

use rivet_core::{
    BackendOp, DType, Device, Error, Result, Tensor,
    autograd::{grad, jvp, no_grad, vjp},
};

const CPU: Device = Device::Cpu;
const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;

fn values(t: &Tensor) -> Result<Vec<f64>> {
    t.to_dtype(DType::F64)?.to_vec()
}

#[test]
fn nonfinite_replacements_discard_even_nonfinite_seeds() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let make = |data: &[f64]| Tensor::from_slice(data, [2, 3], &CPU)?.to_dtype(dtype)?.t();
        let x = make(&[NAN, 2., INF, -INF, 0., -3.])?;
        let d = make(&[NAN, 4., -INF, NAN, 5., 6.])?;
        let f = |x: &Tensor| x.nan_to_num(-1., Some(7.), Some(-9.));
        let (y, dy) = jvp(f, &x, &d)?;
        assert_eq!(values(&y)?, [-1., -9., 2., 0., 7., -3.]);
        let expected = [0., 0., 4., 5., 0., 6.];
        assert_eq!(values(&dy)?, expected);
        assert_eq!(values(&vjp(f, &x)?.1.apply(&d)?)?, expected);
        let df = grad(|t| f(t)?.square()?.sum_all());
        assert_eq!(
            values(&grad(|t| df(t)?.sum_all())(&x)?)?,
            [0., 0., 2., 2., 0., 2.]
        );
        assert!(!no_grad(|| f(&x.require_grad()?))?.requires_grad());
        assert!(CPU.supports_backward_order(BackendOp::NanToNum, dtype, 3));
    }
    Ok(())
}

#[test]
fn strided_reduction_ignores_nan_and_splits_ties() -> Result<()> {
    use BackendOp::{NanMax, NanMean, NanMin, NanSum};
    for dtype in [DType::F32, DType::F64] {
        let make = |row: [f64; 5]| {
            let mut data = [NAN; 10];
            data[..5].copy_from_slice(&row);
            Tensor::from_slice(&data, [2, 5], &CPU)?
                .to_dtype(dtype)?
                .t()
        };
        let x = make([NAN, 2., 2., 4., 4.])?;
        let d = make([NAN, 2., 4., 6., 8.])?;
        for (op, value, dy, expected) in [
            (NanSum, 12., 20., [0., 8., 8., 8., 8.]),
            (NanMean, 3., 5., [0., 2., 2., 2., 2.]),
            (NanMin, 2., 3., [0., 4., 4., 0., 0.]),
            (NanMax, 4., 7., [0., 0., 0., 4., 4.]),
        ] {
            assert!(CPU.supports_backward_order(op, dtype, 3));
            for keep in [true, false] {
                let f = |z: &Tensor| match op {
                    NanSum => z.nan_sum(0, keep),
                    NanMean => z.nan_mean(0, keep),
                    NanMin => z.nan_min(0, keep),
                    _ => z.nan_max(0, keep),
                };
                let (y, push) = jvp(f, &x, &d)?;
                let yv = values(&y)?;
                assert_eq!(yv[0], value);
                if op == NanSum {
                    assert_eq!(yv[1], 0.);
                } else {
                    assert!(yv[1].is_nan());
                }
                assert_eq!(values(&push)?, [dy, 0.]);
                let seed = Tensor::from_slice(&[8., NAN], y.shape(), &CPU)?.to_dtype(dtype)?;
                let dx = vjp(f, &x)?.1.apply(&seed)?.t()?;
                assert_eq!(&values(&dx)?[..5], expected);
                assert_eq!(&values(&dx)?[5..], [0.; 5]);
            }
        }
    }
    Ok(())
}

#[test]
fn empty_lanes_and_infinite_extrema_follow_primal_contract() -> Result<()> {
    let empty = Tensor::zeros([2, 0], DType::F64, &CPU)?.require_grad()?;
    for f in [Tensor::nan_min, Tensor::nan_max] {
        assert!(matches!(
            f(&empty, 1, true),
            Err(Error::EmptyReduction { .. })
        ));
    }
    for f in [Tensor::nan_sum, Tensor::nan_mean] {
        let op = |t: &Tensor| f(t, 1, false);
        let (_, dy) = jvp(op, &empty, &empty)?;
        assert_eq!(values(&dy)?, [0., 0.]);
        assert_eq!(grad(|t| op(t)?.sum_all())(&empty)?.dims(), [2, 0]);
    }
    let x = Tensor::from_slice(&[NAN, INF, INF, -INF, -INF], 5, &CPU)?;
    assert_eq!(
        values(&grad(|t| t.nan_max(0, false))(&x)?)?,
        [0., 0.5, 0.5, 0., 0.]
    );
    assert_eq!(
        values(&grad(|t| t.nan_min(0, false))(&x)?)?,
        [0., 0., 0., 0.5, 0.5]
    );
    Ok(())
}
