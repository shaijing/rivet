#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{Primitive as Op, TensorSpec, grad, hessian},
};

const CPU: Device = Device::Cpu;

fn checked(op: &Op, args: &[&Tensor], dims: &[usize]) -> Result<Tensor> {
    let specs = args.iter().map(|x| TensorSpec::of(x)).collect::<Vec<_>>();
    let refs = specs.iter().collect::<Vec<_>>();
    assert_eq!(op.arity(), args.len(), "{}", op.name());
    let inferred = op.infer(&refs)?;
    assert_eq!(inferred.shape.dims(), dims, "{}", op.name());
    let actual = op.execute(args)?;
    assert_eq!(inferred, TensorSpec::of(&actual), "{}", op.name());
    Ok(actual)
}

#[test]
fn literals_and_unary_functions_agree_with_scalar_math() -> Result<()> {
    let x = 0.5f64;
    for dtype in [DType::F32, DType::F64] {
        let t = checked(&Op::Scalar(x, dtype), &[], &[])?;
        assert_eq!(t.dtype(), dtype);
        let c = checked(&Op::Constant(t.clone()), &[], &[])?;
        assert!(c.same_storage(&t));
        let tolerance = if dtype == DType::F32 { 1e-6 } else { 1e-13 };
        for (op, expected) in [
            (Op::Neg, -x),
            (Op::Sin, x.sin()),
            (Op::Cos, x.cos()),
            (Op::Exp, x.exp()),
            (Op::Log, x.ln()),
            (Op::Tanh, x.tanh()),
            (Op::Sqrt, x.sqrt()),
            (Op::Sigmoid, 1. / (1. + (-x).exp())),
            (Op::Powf(2.5), x.powf(2.5)),
            (Op::StopGradient, x),
        ] {
            let value = checked(&op, &[&t], &[])?
                .to_dtype(DType::F64)?
                .to_scalar::<f64>()?;
            assert!((value - expected).abs() < tolerance, "{}", op.name());
        }
    }
    Ok(())
}

#[test]
fn broadcast_arithmetic_and_strided_shape_operations() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 4.], [2, 1], &CPU)?;
    let y = Tensor::from_slice(&[1f64, 2., 4.], 3, &CPU)?;
    for (op, expected) in [
        (Op::Add, [3., 4., 6., 5., 6., 8.]),
        (Op::Sub, [1., 0., -2., 3., 2., 0.]),
        (Op::Mul, [2., 4., 8., 4., 8., 16.]),
        (Op::Div, [2., 1., 0.5, 4., 2., 1.]),
        (Op::Pow, [2., 4., 16., 4., 16., 256.]),
    ] {
        assert_eq!(checked(&op, &[&x, &y], &[2, 3])?.to_vec::<f64>()?, expected);
    }
    let matrix = checked(&Op::Broadcast([2, 3].into()), &[&x], &[2, 3])?;
    let transpose = checked(&Op::Permute(vec![1, 0]), &[&matrix], &[3, 2])?;
    let flat = checked(&Op::Reshape(6.into()), &[&transpose], &[6])?;
    assert_eq!(flat.to_vec::<f64>()?, [2., 4., 2., 4., 2., 4.]);
    let sum = checked(&Op::Sum(vec![1, 0], true), &[&transpose], &[1, 1])?;
    assert_eq!(sum.to_vec::<f64>()?, [18.]);
    let mean = checked(&Op::Mean(vec![1], false), &[&transpose], &[3])?;
    assert_eq!(mean.to_vec::<f64>()?, [3.; 3]);
    let unchanged = checked(&Op::Mean(vec![], false), &[&transpose], &[3, 2])?;
    assert!(unchanged.same_storage(&transpose));
    Ok(())
}

#[test]
fn abstract_matmul_handles_vectors_and_independent_batch_prefixes() -> Result<()> {
    for (a, b, expected) in [
        (vec![3], vec![3], vec![]),
        (vec![2, 3], vec![3], vec![2]),
        (vec![3], vec![3, 4], vec![4]),
        (vec![3], vec![2, 3, 4], vec![2, 4]),
        (vec![2, 4, 3], vec![3], vec![2, 4]),
        (vec![2, 1, 4, 3], vec![5, 3, 2], vec![2, 5, 4, 2]),
        (vec![0, 4, 3], vec![1, 3, 2], vec![0, 4, 2]),
    ] {
        let x = Tensor::ones(a, DType::F32, &CPU)?;
        let y = Tensor::ones(b, DType::F32, &CPU)?;
        let product = checked(&Op::Matmul, &[&x, &y], &expected)?;
        assert_eq!(product.to_vec::<f32>()?, vec![3.; product.elem_count()]);
    }
    // Infer a multi-gigabyte matrix without constructing either input.
    let a = TensorSpec::new([32768, 2], DType::F64, CPU)?;
    let b = TensorSpec::new([2, 32768], DType::F64, CPU)?;
    assert_eq!(Op::Matmul.infer(&[&a, &b])?.shape.dims(), [32768, 32768]);
    Ok(())
}

#[test]
fn execution_composes_with_ad_and_explicit_stops() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?;
    let f = |t: &Tensor| {
        let cube = Op::Powf(3.).execute(&[t])?;
        let frozen = Op::StopGradient.execute(&[t])?;
        let partial = Op::Mul.execute(&[&frozen, t])?;
        Op::Add.execute(&[&cube, &partial])
    };
    assert_eq!(grad(f)(&x)?.to_scalar::<f64>()?, 14.);
    assert_eq!(grad(grad(f))(&x)?.to_scalar::<f64>()?, 12.);
    assert_eq!(grad(grad(grad(f)))(&x)?.to_scalar::<f64>()?, 6.);

    let a = Tensor::arange(1f64, 9., &CPU)?.reshape([2, 2, 2])?;
    let z = Tensor::from_slice(&[1f64, 2.], 2, &CPU)?;
    let energy = |t: &Tensor| {
        let projected = Op::Matmul.execute(&[&a, t])?;
        let squares = Op::Mul.execute(&[&projected, &projected])?;
        Op::Sum(vec![0, 1], false).execute(&[&squares])
    };
    assert_eq!(grad(energy)(&z)?.to_vec::<f64>()?, [568., 680.]);
    assert_eq!(
        hessian(energy)(&z)?.to_vec::<f64>()?,
        [168., 200., 200., 240.]
    );
    Ok(())
}

#[test]
fn malformed_programs_fail_in_both_paths() -> Result<()> {
    let x = Tensor::ones([2, 3], DType::F32, &CPU)?;
    let y = Tensor::ones(2, DType::F32, &CPU)?;
    let f64_input = x.to_dtype(DType::F64)?;
    let integer = Tensor::ones(2, DType::I64, &CPU)?;
    let scalar = Tensor::full(1f32, (), &CPU)?;
    let empty = Tensor::ones([2, 0, 3], DType::F32, &CPU)?;
    let zeros = checked(&Op::Sum(vec![1], false), &[&empty], &[2, 3])?;
    assert_eq!(zeros.to_vec::<f32>()?, [0.; 6]);
    for (op, args) in [
        (Op::Add, vec![&x]),
        (Op::Sin, vec![]),
        (Op::Scalar(1., DType::F32), vec![&x]),
        (Op::Scalar(1., DType::I64), vec![]),
        (Op::Constant(x.require_grad()?), vec![]),
        (Op::Log, vec![&integer]),
        (Op::Add, vec![&x, &f64_input]),
        (Op::Mul, vec![&x, &y]),
        (Op::Matmul, vec![&x, &y]),
        (Op::Mean(vec![1], false), vec![&empty]),
        (Op::Sum(vec![1, 1], true), vec![&x]),
        (Op::Mean(vec![usize::MAX], false), vec![&x]),
        (Op::Reshape(2.into()), vec![&x]),
        (Op::Reshape([usize::MAX, 2].into()), vec![&x]),
        (Op::Permute(vec![1, 1]), vec![&x]),
        (Op::Broadcast([1, 3].into()), vec![&x]),
        (Op::Broadcast([usize::MAX / 4 + 1].into()), vec![&scalar]),
        (Op::Matmul, vec![&scalar, &x]),
    ] {
        let specs = args
            .iter()
            .map(|arg| TensorSpec::of(arg))
            .collect::<Vec<_>>();
        assert!(
            op.infer(&specs.iter().collect::<Vec<_>>()).is_err(),
            "{}",
            op.name()
        );
        assert!(op.execute(&args).is_err(), "{}", op.name());
    }
    let malformed = TensorSpec {
        shape: [usize::MAX, 2].into(),
        dtype: DType::F32,
        device: CPU,
    };
    assert!(matches!(
        Op::Neg.infer(&[&malformed]),
        Err(Error::ShapeElementCountOverflow)
    ));
    Ok(())
}
