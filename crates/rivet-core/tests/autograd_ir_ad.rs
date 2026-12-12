#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Shape, Tensor,
    autograd::{Program, TensorSpec, grad, jvp_many, make_ir, vjp_many},
};

const CPU: Device = Device::Cpu;

fn scalar(value: f64) -> Result<Tensor> {
    Tensor::full(value, (), &CPU)
}

fn spec(shape: impl Into<Shape>) -> Result<TensorSpec> {
    TensorSpec::new(shape, DType::F64, CPU)
}

fn sequence(shape: impl Into<Shape>, scale: f64, offset: f64) -> Result<Tensor> {
    let shape = shape.into();
    if shape.elem_count() == 0 {
        return Tensor::zeros(shape, DType::F64, &CPU);
    }
    Tensor::arange(0f64, shape.elem_count() as f64, &CPU)?
        .affine(scale, offset)?
        .reshape(shape)
}

fn equal(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(TensorSpec::of(actual), TensorSpec::of(expected));
    assert!(
        actual.all_close(expected, 2e-12, 1e-13, false)?,
        "{:?} != {:?}",
        actual.to_vec::<f64>()?,
        expected.to_vec::<f64>()?
    );
    Ok(())
}

// Compare both program transforms with the eager engines and verify
// their adjoint identity independently of the primal output values.
fn check(program: &Program, args: &[Tensor]) -> Result<()> {
    let ds = args
        .iter()
        .map(|x| x.affine(-0.25, 0.45))
        .collect::<Result<Vec<_>>>()?;
    let (values, expected) = jvp_many(|xs| program.run(xs), args, &ds)?;
    let seeds = values
        .iter()
        .map(|t| sequence(t.shape(), 0.1, -0.7))
        .collect::<Result<Vec<_>>>()?;
    let (_, pull) = vjp_many(|xs| program.run(xs), args)?;
    let gradients = pull.apply(&seeds)?;
    let pushed = program.jvp()?.run(&[args, &ds].concat())?;
    let pulled = program.vjp()?.run(&[args, &seeds].concat())?;
    assert_eq!(pushed.len(), 2 * values.len());
    assert_eq!(pulled.len(), args.len());
    for (actual, reference) in pushed.iter().zip(values.iter().chain(&expected)) {
        equal(actual, reference)?;
    }
    for (actual, reference) in pulled.iter().zip(&gradients) {
        equal(actual, reference)?;
    }
    let pairing = |a: &[Tensor], b: &[Tensor]| -> Result<f64> {
        a.iter().zip(b).try_fold(0., |acc, (u, v)| {
            Ok(acc + u.mul(v)?.sum_all()?.to_scalar::<f64>()?)
        })
    };
    let left = pairing(&pushed[values.len()..], &seeds)?;
    let right = pairing(&ds, &pulled)?;
    assert!(
        (left - right).abs() <= 2e-12 * (1. + left.abs()),
        "{left} != {right}"
    );
    Ok(())
}

#[test]
fn repeated_source_transforms_and_outer_eager_history() -> Result<()> {
    let mut calls = 0;
    let mut f = make_ir(
        |x| {
            calls += 1;
            Ok(vec![x[0].powf(4.)?.add(&x[0].sin()?)?])
        },
        &[spec(())?],
    )?;
    let x = scalar(2.)?;
    for order in 1..=10 {
        f = f.grad()?;
        let actual = f.run(std::slice::from_ref(&x))?[0].to_scalar::<f64>()?;
        let polynomial = [32., 48., 48., 24.].get(order - 1).copied().unwrap_or(0.);
        let expected = polynomial + (2. + order as f64 * std::f64::consts::FRAC_PI_2).sin();
        assert!((actual - expected).abs() < 2e-13, "order {order}: {actual}");
    }
    let derivative = grad(|t| Ok(f.run(std::slice::from_ref(t))?.remove(0)))(&x)?;
    assert!((derivative.to_scalar::<f64>()? + 2f64.cos()).abs() < 2e-13);
    assert_eq!(calls, 1);
    Ok(())
}

#[test]
fn forward_and_transpose_compose_in_seed_and_direction() -> Result<()> {
    let f = make_ir(|xs| Ok(vec![xs[0].powf(3.)?]), &[spec(())?])?;
    // JVP of 3*x^2*c in (d,e) is 6*x*d*c + 3*x^2*e.
    let inputs = [scalar(2.)?, scalar(3.)?, scalar(5.)?, scalar(7.)?];
    let out = f.vjp()?.jvp()?.run(&inputs)?;
    equal(&out[0], &scalar(36.)?)?;
    equal(&out[1], &scalar(264.)?)?;
    // VJP of (x^3, 3*x^2*d) seeded by (s,t).
    let reverse = f.jvp()?.vjp()?.run(&inputs)?;
    equal(&reverse[0], &scalar(312.)?)?;
    equal(&reverse[1], &scalar(84.)?)?;
    let grad = f.vjp()?.grad()?.run(&inputs[..2])?;
    equal(&grad[0], &scalar(36.)?)?;
    equal(&grad[1], &scalar(12.)?)?;
    Ok(())
}

#[test]
fn broadcasted_nonlinear_rules_and_repeated_roots() -> Result<()> {
    let args = [
        Tensor::from_slice(&[0.5f64, 1.2], [2, 1], &CPU)?,
        Tensor::from_slice(&[1.2f64, 2., 2.5], 3, &CPU)?,
    ];
    let f = make_ir(
        |xs| {
            let [x, y] = xs else { unreachable!() };
            let u = x.pow(y)?.div(&x.add(y)?)?;
            let v = u.log()?.sin()?.sub(&u.sqrt()?.cos()?)?.neg()?;
            let w = v.tanh()?.add(&v.sigmoid()?)?.add(&v.exp()?)?;
            Ok(vec![
                u.clone(),
                w,
                u,
                x.clone(),
                y.stop_gradient()?,
                x.scalar(3.)?,
            ])
        },
        &args.each_ref().map(TensorSpec::of),
    )?;
    check(&f, &args)?;
    assert!(f.grad().is_err());
    Ok(())
}

#[test]
fn views_reductions_constants_and_symbolic_zeros() -> Result<()> {
    let x = sequence([3, 2], 0.25, 1.)?.t()?;
    let constant = sequence([3, 2, 1], -0.1, 0.2)?;
    let f = make_ir(
        |xs| {
            let z = xs[0]
                .permute(&[1, 0])?
                .reshape([3, 2, 1])?
                .broadcast_as([3, 2, 4])?;
            let u = z.add(&z.constant(&constant)?)?.permute(&[1, 2, 0])?;
            Ok(vec![
                u.mean(&[2, 0], false)?,
                u.sum(&[1], true)?,
                u.sum(&[], false)?,
                u.stop_gradient()?,
            ])
        },
        &[spec([2, 3])?, spec(4)?],
    )?;
    check(&f, &[x, sequence(4, 0.1, 0.)?])?;
    // A stopped or unused operand stays disconnected even if a numeric
    // derivative would be NaN at its primal.
    let f = make_ir(
        |xs| {
            let z = xs[0].stop_gradient()?.sqrt()?;
            Ok(vec![z.add(&xs[1].powf(0.)?)?])
        },
        &[spec(())?, spec(())?, spec(3)?],
    )?;
    let args = [scalar(0.)?, scalar(0.)?, sequence(3, 1., 0.)?];
    let dx = f.grad()?.run(&args)?;
    for (x, g) in args.iter().zip(dx) {
        equal(&g, &x.zeros_like()?)?;
    }
    let pushed = f.jvp()?.run(&[&args[..], &args[..]].concat())?;
    equal(&pushed[1], &scalar(0.)?)?;
    Ok(())
}

#[test]
fn vector_and_batched_matmul_adjoints() -> Result<()> {
    for (a, b) in [
        (vec![3], vec![3]),
        (vec![3], vec![3, 4]),
        (vec![2, 3], vec![3]),
        (vec![3], vec![2, 1, 3, 4]),
        (vec![2, 1, 4, 3], vec![3]),
        (vec![2, 1, 4, 3], vec![1, 5, 3, 2]),
        (vec![1, 4, 3], vec![0, 3, 2]),
        (vec![2, 0], vec![0, 3]),
    ] {
        let args = [sequence(a, 0.125, -0.25)?, sequence(b, -0.25, 1.5)?];
        let f = make_ir(
            |p| Ok(vec![p[0].matmul(&p[1])?]),
            &args.each_ref().map(TensorSpec::of),
        )?;
        check(&f, &args)?;
    }
    Ok(())
}

#[test]
fn empty_broadcast_and_program_signatures() -> Result<()> {
    let f = make_ir(
        |xs| Ok(vec![xs[0].broadcast_as([2, 0, 3])?]),
        &[spec([1, 3])?],
    )?;
    let x = sequence([1, 3], 1., 0.)?;
    check(&f, std::slice::from_ref(&x))?;
    assert!(f.grad().is_err());
    assert!(f.jvp()?.run(std::slice::from_ref(&x)).is_err());
    assert!(f.vjp()?.run(&[x.clone(), x.clone()]).is_err());
    let empty = make_ir(|_| Ok(vec![]), &[TensorSpec::of(&x)])?;
    assert!(empty.grad().is_err());
    assert!(empty.jvp()?.run(&[x.clone(), x.clone()])?.is_empty());
    equal(
        &empty.vjp()?.run(std::slice::from_ref(&x))?[0],
        &x.zeros_like()?,
    )?;
    Ok(())
}

#[test]
fn fully_specialized_programs_have_typed_zero_tangents_and_no_gradients() -> Result<()> {
    let x = Tensor::full(2f32, [2, 3], &CPU)?;
    let f = make_ir(
        |xs| Ok(vec![xs[0].square()?, xs[0].sum_all()?]),
        &[TensorSpec::of(&x)],
    )?
    .specialize(&[Some(x.clone())])?;
    assert!(f.inputs().is_empty());
    let y = f.jvp()?.run(&[])?;
    assert_eq!(y.len(), 4);
    assert_eq!(y[0].to_vec::<f32>()?, [4.; 6]);
    assert_eq!(y[1].to_scalar::<f32>()?, 12.);
    assert_eq!(y[2].dims(), [2, 3]);
    assert_eq!(y[2].to_vec::<f32>()?, [0.; 6]);
    assert_eq!(y[3].to_scalar::<f32>()?, 0.);
    assert!(f.vjp()?.run(&y[..2])?.is_empty());
    let f =
        make_ir(|xs| Ok(vec![xs[0].sum_all()?]), &[TensorSpec::of(&x)])?.specialize(&[Some(x)])?;
    assert!(f.grad()?.run(&[])?.is_empty());
    Ok(())
}

#[test]
fn weighted_error_third_mixed_partial_batches_seed_and_direction() -> Result<()> {
    // f = sum_ij w_j (x_i - y_j)^2. Differentiate in x, push in y,
    // then transpose with an x-shaped seed and read the w block.
    let f = make_ir(
        |p| Ok(vec![p[0].weighted_squared_error(&p[1], &p[2])?]),
        &[spec([2, 1])?, spec(3)?, spec(3)?],
    )?;
    let third = f.grad()?.jvp()?.vjp()?;
    let mut axes = [None; 12];
    axes[4] = Some(0);
    axes[9] = Some(0);
    let mapped = third.vmap(2, &axes, &[Some(0)])?;
    let x = sequence([2, 1], 1., -1.)?;
    let y = sequence(3, 0.25, 0.5)?;
    let w = sequence(3, 1., 1.)?;
    let dy = sequence([2, 3], 1., -2.)?;
    let seed = sequence([2, 2, 1], 1., 1.)?;
    let values = mapped.run(&[
        x.clone(),
        y.clone(),
        w.clone(),
        x.zeros_like()?,
        dy.clone(),
        w.zeros_like()?,
        x.zeros_like()?,
        y.zeros_like()?,
        w.zeros_like()?,
        seed.clone(),
        y.zeros_like()?,
        w.zeros_like()?,
    ])?;
    let sums = seed.sum(1)?.affine(-2., 0.)?;
    equal(&values[2], &dy.broadcast_mul(&sums)?)?;
    equal(&values[4], &w.broadcast_mul(&sums)?)
}
