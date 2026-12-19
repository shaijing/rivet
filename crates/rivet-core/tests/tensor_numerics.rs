use std::f64::consts::{FRAC_PI_2, PI};

use rivet_core::{DType, Device, Error, Result, Tensor};

const CPU: Device = Device::Cpu;

fn check(x: &Tensor, expected: &[f64], tolerance: f64) -> Result<()> {
    let actual = x.to_dtype(DType::F64)?.to_vec::<f64>()?;
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= tolerance,
            "value {i}: {a} != {b}"
        );
    }
    Ok(())
}

#[test]
fn softmax_uses_masked_lanes_and_direct_log_probabilities() -> Result<()> {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let data = Tensor::from_slice(
        &[1000., -1000., inf, inf, -inf, -inf, nan, 1.],
        (4, 2),
        &CPU,
    )?
    .t()?;
    let ln2 = std::f64::consts::LN_2;
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = data.t()?.to_dtype(dtype)?.t()?;
        let tol = match dtype {
            DType::F64 => 1e-12,
            DType::F32 => 1e-6,
            _ => 0.003,
        };
        check(&x.softmax(0)?, &[1., 0.5, 0.5, nan, 0., 0.5, 0.5, nan], tol)?;
        check(
            &x.log_softmax(0)?,
            &[0., -ln2, -ln2, nan, -2000., -ln2, -ln2, nan],
            tol,
        )?;
        let mask = Tensor::from_slice(&[0u8, 2], (2, 1), &CPU)?;
        check(
            &x.masked_softmax(&mask, 0)?,
            &[0., 0., 0., 0., 1., 1., 1., 1.],
            tol,
        )?;
        let none = Tensor::full(0u8, (), &CPU)?;
        check(&x.masked_softmax(&none, 0)?, &[0.; 8], tol)?;
    }
    let empty = data.narrow(0, 2, 0)?;
    assert_eq!(empty.softmax(0)?.dims(), &[0, 4]);
    assert!(matches!(data.softmax(2), Err(Error::InvalidDim { .. })));
    assert!(matches!(
        data.masked_softmax(&data, 1),
        Err(Error::UnexpectedDType { .. })
    ));
    assert!(Tensor::ones(2, DType::U8, &CPU)?.softmax(0).is_err());
    assert!(Tensor::full(2f32, (), &CPU)?.softmax(0).is_err());
    Ok(())
}

#[test]
fn special_functions_and_activations_handle_extreme_inputs() -> Result<()> {
    let x = Tensor::from_slice(&[0., FRAC_PI_2, PI], 3, &CPU)?;
    check(&x.sin()?, &[0., 1., 0.], 1e-15)?;
    check(&x.rad2deg()?.deg2rad()?, &[0., FRAC_PI_2, PI], 1e-15)?;
    let x = Tensor::from_slice(&[-1f64, 0., 1.], 3, &CPU)?;
    check(
        &x.atan2_scalar(-1.0f64)?,
        &[-0.75 * PI, PI, 0.75 * PI],
        1e-15,
    )?;
    check(
        &x.erf()?,
        &[-0.8427007929497149, 0., 0.8427007929497149],
        1e-15,
    )?;
    check(
        &x.gelu_erf()?,
        &[-0.15865525393145707, 0., 0.8413447460685429],
        1e-15,
    )?;
    check(
        &x.gelu()?,
        &[-0.15880800939172324, 0., 0.8411919906082768],
        1e-15,
    )?;
    check(&x.leaky_relu(0.125)?, &[-0.125, 0., 1.], 1e-15)?;
    let mag = Tensor::full(3e300f64, (), &CPU)?;
    assert!((mag.hypot_scalar(4e300f64)?.to_scalar::<f64>()? / 5e300 - 1.).abs() < 1e-14);
    let inf = f64::INFINITY;
    let x = Tensor::from_slice(&[-inf, -1000., 0., 1000., inf, f64::NAN], 6, &CPU)?;
    check(&x.sigmoid()?, &[0., 0., 0.5, 1., 1., f64::NAN], 1e-14)?;
    check(
        &x.softplus()?,
        &[0., 0., std::f64::consts::LN_2, 1000., inf, f64::NAN],
        1e-14,
    )?;
    for op in [x.silu()?, x.gelu()?, x.gelu_erf()?, x.relu()?] {
        check(&op, &[0., 0., 0., 1000., inf, f64::NAN], 1e-14)?;
    }
    Ok(())
}

#[test]
fn signed_division_and_bitwise_preserve_integer_domain() -> Result<()> {
    let x = Tensor::from_slice(&[-7i64, 7, i64::MIN], (3, 1), &CPU)?;
    let y = Tensor::from_slice(&[3i64, -3], 2, &CPU)?;
    assert_eq!(x.remainder(&y)?.to_vec::<i64>()?, [2, -1, 1, -2, 1, -2]);
    assert_eq!(x.fmod(&y)?.to_vec::<i64>()?, [-1, -1, 1, 1, -2, -2]);
    assert_eq!(
        x.floor_divide(&y)?.to_vec::<i64>()?,
        [-3, 2, 2, -3, -3074457345618258603, 3074457345618258602]
    );
    assert_eq!(
        x.floor_divide_scalar(-1i64)?.to_vec::<i64>()?,
        [7, -7, i64::MIN]
    );
    assert_eq!(x.remainder_scalar(-1i64)?.to_vec::<i64>()?, [0; 3]);
    assert!(matches!(
        x.fmod_scalar(0i64),
        Err(Error::DivisionByZero { .. })
    ));
    assert_eq!(
        x.bitwise_right_shift_scalar(1i64)?.to_vec::<i64>()?,
        [-4, 3, i64::MIN / 2]
    );
    assert_eq!(
        x.bitwise_left_shift_scalar(63i64)?.to_vec::<i64>()?,
        [i64::MIN, i64::MIN, 0]
    );
    for count in [-1i64, 64, i64::MAX] {
        assert!(matches!(
            x.bitwise_right_shift_scalar(count),
            Err(Error::InvalidIntegerOperand { .. })
        ));
    }
    let v = Tensor::from_slice(&[0u8, 1, 255], 3, &CPU)?;
    assert_eq!(v.bitwise_not()?.to_vec::<u8>()?, [255, 254, 0]);
    assert_eq!(
        v.bitwise_left_shift_scalar(7u8)?.to_vec::<u8>()?,
        [0, 128, 128]
    );
    let p = Tensor::from_slice(&[0u8, 3, 2], 3, &CPU)?;
    assert_eq!(v.powi(&p)?.to_vec::<u8>()?, [1, 1, 1]);
    assert!(x.powi(&y).is_err());
    Ok(())
}

#[test]
fn signed_integer_exponents_preserve_bounds_and_precision() -> Result<()> {
    let x = Tensor::from_slice(&[-2.0f64, 1.0], (2, 1), &CPU)?;
    let powers = Tensor::from_slice(&[i32::MIN, -3, 0, 5], 4, &CPU)?;
    check(
        &x.powi(&powers)?,
        &[0., -0.125, 1., -32., 1., 1., 1., 1.],
        0.,
    )?;
    let subnormal = x.powi(&Tensor::full(-1024i64, (), &CPU)?)?;
    assert_eq!(subnormal.to_vec::<f64>()?[0], f64::MIN_POSITIVE / 4.);
    let big = Tensor::full(i64::MAX, (), &CPU)?;
    assert!(matches!(
        x.powi(&big),
        Err(Error::InvalidIntegerOperand { .. })
    ));
    assert_eq!(
        Tensor::full(-1i16, (), &CPU)?
            .powi(&big)?
            .to_scalar::<i16>()?,
        -1
    );
    assert!(x.powi(&x).is_err());
    Ok(())
}
