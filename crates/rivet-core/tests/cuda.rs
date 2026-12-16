#![cfg(feature = "cuda")]
use rivet_core::{DType, Device, Error, OpId, OpParams, Result, Tensor, cuda_device_count};

#[test]
fn cuda_checks_inputs() -> Result<()> {
    let a = Tensor::ones((2, 2), DType::F32, &Device::Cpu)?;
    assert!(a.cuda(cuda_device_count()).is_err());
    assert!(!Device::Cuda(0).supports(OpId::Matmul, DType::I64));
    Ok(())
}

#[test]
fn resident_cuda_ops() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let a = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], (2, 3), &Device::Cpu)?;
    let x = a.cuda(0)?;
    let y = a.t()?.cuda(0)?;
    assert!(x.add(&y).is_err());
    assert!(x.matmul(&x).is_err());
    let z = x.matmul(&y)?;
    assert_eq!(z.dims(), &[2, 2]);
    assert_eq!(
        z.add(&z)?
            .sub(&z)?
            .mul(&z)?
            .div(&z)?
            .cpu()?
            .to_vec::<f32>()?,
        [14., 32., 32., 77.]
    );
    let empty = Tensor::zeros((2, 0), DType::F32, &Device::Cpu)?;
    let e = empty.cuda(0)?;
    assert_eq!(e.add(&e)?.cpu()?.dims(), &[2, 0]);
    assert_eq!(
        e.matmul(&empty.t()?.cuda(0)?)?.cpu()?.to_vec::<f32>()?,
        [0.; 4]
    );
    Ok(())
}

#[test]
fn cuda_tensor_views_and_transfers() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let gpu = Device::Cuda(0);
    assert!(gpu.supports(OpId::Add, DType::F32));
    assert!(gpu.supports(OpId::Add, DType::F64));
    let x = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], (2, 3), &gpu)?;
    assert_eq!(x.device(), &gpu);
    let t = x.t()?;
    assert!(x.same_storage(&t));
    assert!(x.cpu_view().is_err());
    assert!(x.clone().try_into_exclusive().is_err());
    assert!(!x.contains_nan()?);
    assert_eq!(
        x.neg()?.cpu()?.to_vec::<f32>()?,
        [-1., -2., -3., -4., -5., -6.]
    );
    assert!(x.sum_dims(&[], false)?.same_storage(&x));
    assert!(matches!(
        Tensor::apply(OpId::Svd, &[&x], &OpParams::None),
        Err(Error::UnsupportedBackendOperation { op: "svd" })
    ));
    let ints = x.to_dtype(DType::I32)?;
    assert!(matches!(
        ints.div(&ints),
        Err(Error::UnsupportedDTypeForOp {
            op: "div",
            dtype: DType::I32
        })
    ));
    assert!(x.add(&x.cpu()?).is_err());
    let c = t.contiguous()?;
    assert!(!t.same_storage(&c));
    assert_eq!(c.cpu()?.to_vec::<f32>()?, [1., 4., 2., 5., 3., 6.]);
    let copy = t.copy()?;
    assert_eq!(copy.stride(), t.stride());
    assert!(!copy.same_storage(&t));
    assert_eq!(copy.cpu()?.to_vec::<f32>()?, c.cpu()?.to_vec::<f32>()?);
    let b = Tensor::ones(2, DType::F32, &gpu)?;
    assert_eq!(
        t.broadcast_add(&b)?.cpu()?.to_vec::<f32>()?,
        [2., 5., 3., 6., 4., 7.]
    );
    assert_eq!(x.matmul(&t)?.cpu()?.to_vec::<f32>()?, [14., 32., 32., 77.]);
    assert_eq!(x.narrow(1, 1, 2)?.cpu()?.to_vec::<f32>()?, [2., 3., 5., 6.]);
    gpu.synchronize()
}

#[test]
fn cuda_storage_preserves_bits_and_element_offsets() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    use half::{bf16, f16};
    let gpu = Device::Cuda(0);
    macro_rules! check {
        ($ty:ty, $values:expr) => {{
            let values: [$ty; 4] = $values;
            let x = Tensor::from_slice(&values, (2, 2), &gpu)?;
            let host = Tensor::from_slice(&values, (2, 2), &Device::Cpu)?;
            assert_eq!(x.dtype(), host.dtype());
            assert_eq!(x.storage_bytes(), size_of_val(&values));
            let same_bits = |a: &Tensor, b: &Tensor| -> Result<()> {
                let actual = a.cpu()?.to_vec::<$ty>()?;
                let expected = b.to_vec::<$ty>()?;
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(a.to_ne_bytes(), b.to_ne_bytes());
                }
                Ok(())
            };
            same_bits(&x, &host)?;
            same_bits(&x.t()?.contiguous()?, &host.t()?)?;
            same_bits(&x.t()?.copy()?, &host.t()?)?;
            same_bits(&host.t()?.cuda(0)?, &host.t()?)?;
            same_bits(&x.narrow(1, 1, 1)?, &host.narrow(1, 1, 1)?)?;
            let empty = Tensor::zeros((0, 3), x.dtype(), &gpu)?.cpu()?;
            assert_eq!(empty.dtype(), x.dtype());
            assert_eq!(empty.dims(), [0, 3]);
        }};
    }
    check!(u8, [0, 1, 128, u8::MAX]);
    check!(u32, [0, 1, 1 << 31, u32::MAX]);
    check!(i16, [i16::MIN, -1, 0, i16::MAX]);
    check!(i32, [i32::MIN, -1, 0, i32::MAX]);
    check!(i64, [i64::MIN, -1, (1 << 53) + 1, i64::MAX]);
    check!(
        f16,
        [
            f16::from_bits(1),
            f16::NEG_ZERO,
            f16::from_bits(0x7e23),
            f16::INFINITY
        ]
    );
    check!(
        bf16,
        [
            bf16::from_bits(1),
            bf16::NEG_ZERO,
            bf16::from_bits(0x7fc5),
            bf16::INFINITY
        ]
    );
    check!(
        f32,
        [
            f32::from_bits(1),
            -0.,
            f32::from_bits(0x7fc01234),
            f32::INFINITY
        ]
    );
    check!(
        f64,
        [
            f64::from_bits(1),
            -0.,
            f64::from_bits(0x7ff8000000001234),
            f64::INFINITY
        ]
    );
    Ok(())
}

#[test]
fn cuda_unary_parity() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let x = Tensor::from_slice(
        &[-1.25f32, -0.5, 0., 0.25, 0.875, 1.5],
        (2, 3),
        &Device::Cpu,
    )?;
    let y = x.cuda(0)?.t()?;
    let x = x.t()?;
    for id in [
        OpId::Neg,
        OpId::Abs,
        OpId::Relu,
        OpId::Sign,
        OpId::Floor,
        OpId::Ceil,
        OpId::Trunc,
        OpId::Exp,
        OpId::Log,
        OpId::Log1p,
        OpId::Sqrt,
        OpId::Recip,
        OpId::Rsqrt,
        OpId::Sin,
        OpId::Cos,
        OpId::Tan,
        OpId::Asin,
        OpId::Acos,
        OpId::Atan,
        OpId::Sinh,
        OpId::Cosh,
        OpId::Tanh,
        OpId::Asinh,
        OpId::Acosh,
        OpId::Atanh,
        OpId::Erf,
        OpId::Deg2Rad,
        OpId::Rad2Deg,
        OpId::Sigmoid,
        OpId::Silu,
        OpId::Gelu,
        OpId::GeluErf,
        OpId::Softplus,
    ] {
        let run = |v: &Tensor| -> Result<Vec<f32>> {
            let rivet_core::OpResult::Tensor(t) = Tensor::apply(id, &[v], &OpParams::None)? else {
                panic!()
            };
            t.cpu()?.to_vec::<f32>()
        };
        for (a, b) in run(&x)?.into_iter().zip(run(&y)?) {
            assert!(
                a == b || a.is_nan() && b.is_nan() || (a - b).abs() < 1e-5,
                "{id} {a} {b}"
            );
        }
    }
    Ok(())
}

#[test]
fn cuda_comparison_masks() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let d = &Device::Cuda(0);
    let x = Tensor::from_slice(&[-3i64, 0, 7], (3, 1), d)?;
    let y = Tensor::from_slice(&[-1i64, 2], (1, 2), d)?;
    let mask = x.lt(&y)?;
    assert_eq!(mask.cpu()?.to_vec::<u8>()?, [1, 1, 0, 1, 0, 0]);
    assert_eq!(
        mask.where_cond(&x, &y)?.cpu()?.to_vec::<i64>()?,
        [-3, -3, -1, 0, -1, 2]
    );
    assert_eq!(x.ge_scalar(0i64)?.cpu()?.to_vec::<u8>()?, [0, 1, 1]);
    let f = Tensor::from_slice(&[-0f32, 0., f32::NAN], 3, d)?;
    let m = f.minimum_scalar(0f32)?.cpu()?.to_vec::<f32>()?;
    assert_eq!(m[0].to_bits(), (-0f32).to_bits());
    assert_eq!(m[2], 0.);
    Ok(())
}

#[test]
fn cuda_reduction_parity() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let x = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6., 7., 8.], (2, 2, 2), &Device::Cpu)?;
    let y = x.cuda(0)?;
    for (a, b) in [
        (x.sum_dims(&[0, -1], true)?, y.sum_dims(&[0, -1], true)?),
        (x.prod_all()?, y.prod_all()?),
        (x.max(1)?, y.max(1)?),
        (x.min_all()?, y.min_all()?),
        (x.mean(2)?, y.mean(2)?),
        (x.std(0)?, y.std(0)?),
    ] {
        assert_eq!(a.dims(), b.dims());
        assert_eq!(a.to_vec::<f32>()?, b.cpu()?.to_vec::<f32>()?);
    }
    let (v, m) = y.var_mean(1)?;
    assert_eq!(v.cpu()?.to_vec::<f32>()?, [2.; 4]);
    assert_eq!(m.cpu()?.to_vec::<f32>()?, [2., 3., 6., 7.]);
    assert_eq!(y.argmax(2)?.cpu()?.to_vec::<i64>()?, [1; 4]);
    let z = Tensor::zeros((2, 0), DType::F32, y.device())?;
    assert_eq!(z.sum(1)?.cpu()?.to_vec::<f32>()?, [0.; 2]);
    assert_eq!(z.prod(1)?.cpu()?.to_vec::<f32>()?, [1.; 2]);
    assert!(z.min(1).is_err());
    Ok(())
}

#[test]
fn cuda_batched_matrix_and_vectors() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let d = &Device::Cuda(0);
    let x = Tensor::from_slice(&[3f32, -4.], 2, d)?;
    assert_eq!(x.dot(&x)?.cpu()?.to_vec::<f32>()?, [25.]);
    assert_eq!(x.norm()?.cpu()?.to_vec::<f32>()?, [5.]);
    assert_eq!(x.norm_l1()?.cpu()?.to_vec::<f32>()?, [7.]);
    assert_eq!(x.outer(&x)?.cpu()?.to_vec::<f32>()?, [9., -12., -12., 16.]);
    let a = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 1, 1, 2), d)?;
    let b = Tensor::ones((3, 2, 1), DType::F32, d)?;
    let c = a.broadcast_matmul(&b)?;
    assert_eq!(c.dims(), [2, 3, 1, 1]);
    assert_eq!(c.cpu()?.to_vec::<f32>()?, [3., 3., 3., 7., 7., 7.]);
    Ok(())
}

#[test]
fn cuda_normalization_and_scans() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let d = &Device::Cuda(0);
    let x = Tensor::from_slice(
        &[f32::INFINITY, 1., f32::INFINITY, f32::NAN, 3., 4.],
        (2, 3),
        d,
    )?;
    let mask = Tensor::from_slice(&[1u8, 0], (2, 1), d)?;
    let p = x.masked_softmax(&mask, 1)?;
    assert_eq!(p.cpu()?.to_vec::<f32>()?, [0.5, 0., 0.5, 0., 0., 0.]);
    let p = x.softmax(1)?.cpu()?.to_vec::<f32>()?;
    assert!(p[3..].iter().all(|v| v.is_nan()));
    let x = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), d)?;
    assert_eq!(x.cumsum(0)?.cpu()?.to_vec::<f32>()?, [1., 2., 4., 6.]);
    assert_eq!(x.cumprod(1)?.cpu()?.to_vec::<f32>()?, [1., 2., 3., 12.]);
    assert_eq!(
        x.powf(2.)?.add_scalar(1f32)?.cpu()?.to_vec::<f32>()?,
        [2., 5., 10., 17.]
    );
    assert_eq!(
        x.hypot(&x.zeros_like()?)?.cpu()?.to_vec::<f32>()?,
        [1., 2., 3., 4.]
    );
    Ok(())
}

#[test]
fn cuda_classification_truth_and_join() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let d = &Device::Cuda(0);
    let x = Tensor::from_slice(&[1f64, f64::NAN, f64::INFINITY, 2.], (2, 2), d)?;
    assert!(x.contains_nan()?);
    let mask = x.is_nan()?.logical_or(&x.is_inf()?)?;
    assert_eq!(
        mask.logical_not()?.cpu()?.to_vec::<u8>()?,
        x.is_finite()?.cpu()?.to_vec::<u8>()?
    );
    assert_eq!(mask.any_dim(0, true)?.cpu()?.to_vec::<u8>()?, [1, 1]);
    assert_eq!(mask.all()?.cpu()?.to_vec::<u8>()?, [0]);
    let e = Tensor::zeros((2, 0), DType::U8, d)?;
    assert_eq!(e.all_dim(1, false)?.cpu()?.to_vec::<u8>()?, [1, 1]);
    assert_eq!(
        Tensor::cat(&[&mask, &e, &mask], 1)?.cpu()?.to_vec::<u8>()?,
        [0, 1, 0, 1, 1, 0, 1, 0]
    );
    let v = Tensor::stack(&[&mask, &mask.logical_not()?], 2)?;
    assert_eq!(v.dims(), [2, 2, 2]);
    assert_eq!(v.cpu()?.to_vec::<u8>()?, [0, 1, 1, 0, 1, 0, 0, 1]);
    Ok(())
}

#[test]
fn cuda_numeric_edges() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let d = &Device::Cuda(0);
    let a = Tensor::from_slice(&[i32::MIN, -1, 0, 7], (2, 2), d)?;
    let b = Tensor::from_slice(&[1i32, 7], 2, d)?;
    assert!(matches!(
        a.logical_or(&a),
        Err(Error::UnexpectedDType { .. })
    ));
    assert_eq!(a.bitwise_and(&b)?.cpu()?.to_vec::<i32>()?, [0, 7, 0, 7]);
    assert_eq!(
        a.bitwise_not()?.cpu()?.to_vec::<i32>()?,
        [i32::MAX, 0, -1, -8]
    );
    assert_eq!(a.neg()?.cpu()?.to_vec::<i32>()?, [i32::MIN, 1, 0, -7]);
    assert_eq!(a.affine(2., 1.)?.cpu()?.to_vec::<i32>()?, [1, -1, 1, 15]);
    let x = Tensor::from_slice(
        &[1000f64, 1000., f64::NEG_INFINITY, f64::NEG_INFINITY],
        (2, 2),
        d,
    )?;
    let v = x.log_sum_exp_dims(&[-1], false)?.cpu()?.to_vec::<f64>()?;
    assert!((v[0] - 1000. - std::f64::consts::LN_2).abs() < 1e-12);
    assert_eq!(v[1], f64::NEG_INFINITY);
    let x = Tensor::from_slice(&[1e-12f64, -1e-12, 0.], 3, d)?;
    for (a, b) in x
        .expm1()?
        .cpu()?
        .to_vec::<f64>()?
        .into_iter()
        .zip(x.cpu()?.expm1()?.to_vec::<f64>()?)
    {
        assert!((a - b).abs() < 1e-24);
    }
    Ok(())
}

#[test]
fn cuda_matrix_updates_ignore_zero_weighted_inputs() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let d = &Device::Cuda(0);
    let base = Tensor::from_slice(&[f32::NAN; 4], (2, 2), d)?;
    let a = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), d)?;
    let b = Tensor::ones((2, 2), DType::F32, d)?;
    assert_eq!(
        base.addmm(&a, &b, 2., 0.)?.cpu()?.to_vec::<f32>()?,
        [6., 6., 14., 14.]
    );
    assert_eq!(b.addmm(&base, &a, 0., 2.)?.cpu()?.to_vec::<f32>()?, [2.; 4]);
    assert_eq!(a.gram(true)?.cpu()?.to_vec::<f32>()?, [10., 14., 14., 20.]);
    let v = Tensor::ones((3, 2), DType::F32, d)?;
    assert_eq!(
        a.batch_mv(&v, true)?.cpu()?.to_vec::<f32>()?,
        [4., 6., 4., 6., 4., 6.]
    );
    let m = Tensor::ones((3, 2, 2), DType::F32, d)?;
    assert_eq!(
        base.addbmm(&a, &m, 1., 0.)?.cpu()?.to_vec::<f32>()?,
        [9., 9., 21., 21.]
    );
    Ok(())
}

#[test]
fn cuda_angle_factors_preserve_double_precision() -> Result<()> {
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let values = [0.5f64, 1.25, 2.75, 0.125, 1.75, 3.125];
    let x = Tensor::from_slice(&values, (2, 3), &Device::Cuda(0))?;
    assert_eq!(
        x.rad2deg()?.cpu()?.to_vec::<f64>()?,
        values.map(f64::to_degrees)
    );
    assert_eq!(
        x.deg2rad()?.cpu()?.to_vec::<f64>()?,
        values.map(f64::to_radians)
    );
    Ok(())
}

#[test]
fn cuda_sampling() -> Result<()> {
    use rivet_core::{Generator, OpResult};
    if cuda_device_count() == 0 {
        return Ok(());
    }
    let d = Device::Cuda(0);
    let mut rng = Generator::new(0);
    let mut replay = rng.clone();
    let x = Tensor::rand(513, DType::F64, &d, &mut rng)?;
    let values = x.cpu()?.to_vec::<f64>()?;
    // Published Philox4x32-10 zero counter, zero key vector.
    assert_eq!(
        values[0],
        (0x6627e8d5e169c58du64 >> 11) as f64 / (1u64 << 53) as f64
    );
    assert!(values.iter().all(|v| (0.0..1.0).contains(v)));
    let OpResult::Tensor(y) =
        Tensor::apply_with_rng(OpId::RandLike, &[&x], &OpParams::None, &mut replay)?
    else {
        panic!()
    };
    assert_eq!(values, y.cpu()?.to_vec::<f64>()?);
    assert_eq!(rng.state(), replay.state());
    let normal = x.randn_like(&mut rng)?.cpu()?.to_vec::<f64>()?;
    assert!(normal.iter().all(|v| v.is_finite()));
    assert!(normal.iter().sum::<f64>().abs() < 80.);
    let ints = Tensor::randint(-7, 5, 513, DType::I64, &d, &mut rng)?
        .cpu()?
        .to_vec::<i64>()?;
    assert!(ints.iter().all(|v| (-7..5).contains(v)));
    let mut ids = Tensor::randperm(513, &d, &mut rng)?
        .cpu()?
        .to_vec::<i64>()?;
    ids.sort_unstable();
    assert_eq!(ids, (0..513).collect::<Vec<_>>());
    let w = Tensor::from_slice(&[0f32, 2., 1., 0., 0., 0.], (3, 2), &d)?.t()?;
    assert_eq!(w.categorical(&mut rng)?.cpu()?.to_vec::<i64>()?, [1, 0]);
    assert_eq!(
        w.multinomial(1, false, &mut rng)?.cpu()?.to_vec::<i64>()?,
        [1, 0]
    );
    let state = rng.state();
    assert!(w.multinomial(2, false, &mut rng).is_err());
    assert!(Tensor::randint(0, 257, 1, DType::U8, &d, &mut rng).is_err());
    Tensor::rand(0, DType::F32, &d, &mut rng)?;
    assert_eq!(rng.state(), state);
    Ok(())
}
