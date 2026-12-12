#![cfg(feature = "autograd")]

use rivet_core::{
    BackendOp, DType, Device, Result, Tensor,
    autograd::{
        Primitive, PrimitiveRegistry, PrimitiveTransform::*, TensorSpec, grad, linearize_many,
        make_ir, vjp_many,
    },
};

const CPU: Device = Device::Cpu;

fn check(value: &Tensor, expected: &[f64]) -> Result<()> {
    let tol = if value.dtype() == DType::F32 {
        3e-6
    } else {
        2e-14
    };
    let actual = value.to_dtype(DType::F64)?.to_vec::<f64>()?;
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{a} vs {b}");
    }
    Ok(())
}

#[test]
fn two_input_partials_broadcast_and_sum_shared_axes() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let t = |x: f64| Tensor::full(x, (), &CPU)?.to_dtype(dtype);
        let inputs = [t(3.)?.broadcast_as([2, 1])?, t(-4.)?.broadcast_as([3])?];
        let dirs = [t(2.)?.broadcast_as([2, 1])?, t(-1.)?.broadcast_as([3])?];
        let seed = [t(2.)?.broadcast_as([2, 3])?];
        for (op, backend, value, dy, dx) in [
            (
                Primitive::Atan2,
                BackendOp::Atan2,
                3f64.atan2(-4.),
                -4. / 25.,
                -3. / 25.,
            ),
            (Primitive::Hypot, BackendOp::Hypot, 5., 3. / 5., -4. / 5.),
        ] {
            assert!(CPU.supports_backward_order(backend, dtype, 3));
            let evaluate = |a: &[Tensor]| Ok(vec![op.execute(&[&a[0], &a[1]])?]);
            let (values, push) = linearize_many(evaluate, &inputs)?;
            check(&values[0], &[value; 6])?;
            let (_, pull) = vjp_many(evaluate, &inputs)?;
            let p = make_ir(
                |xs| Ok(vec![xs[0].bind(op.clone(), &[&xs[0], &xs[1]])?]),
                &inputs.each_ref().map(TensorSpec::of),
            )?;
            let (_, staged) = p.linearize()?.run(&inputs)?;
            for map in [push.verified()?, staged] {
                check(&map.apply(&dirs)?[0], &[2. * dy - dx; 6])?;
                let transposed = map.transpose()?;
                for grads in [pull.apply(&seed)?, transposed.apply(&seed)?] {
                    check(&grads[0], &[6. * dy; 2])?;
                    check(&grads[1], &[4. * dx; 3])?;
                }
                check(
                    &transposed.transpose()?.apply(&dirs)?[0],
                    &[2. * dy - dx; 6],
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn scalar_partials_and_derivatives_through_order_three() -> Result<()> {
    let x = Tensor::full(3f64, (), &CPU)?;
    for angle in [false, true] {
        let f = |t: &Tensor| {
            if angle {
                t.atan2_scalar(4f64)
            } else {
                t.hypot_scalar(4f64)
            }
        };
        let mut p = make_ir(
            |a| {
                Ok(vec![if angle {
                    a[0].atan2_scalar(4.)?
                } else {
                    a[0].hypot_scalar(4.)?
                }])
            },
            &[TensorSpec::of(&x)],
        )?;
        let expected = if angle {
            [0.16, -0.0384, 0.005632]
        } else {
            [0.6, 0.128, -0.04608]
        };
        for (y, d) in [grad(f)(&x)?, grad(grad(f))(&x)?, grad(grad(grad(f)))(&x)?]
            .iter()
            .zip(expected)
        {
            check(y, &[d])?;
            p = p.grad()?;
            check(&p.run(std::slice::from_ref(&x))?[0], &[d])?;
        }
    }
    Ok(())
}

#[test]
fn normalized_partials_cover_extreme_scales_and_the_origin() -> Result<()> {
    let x = Tensor::from_slice(
        &[f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1), 0.],
        4,
        &CPU,
    )?;
    let args = [x.clone(), x.clone()];
    for op in [Primitive::Hypot, Primitive::Atan2] {
        let (_, pb) = vjp_many(|a| Ok(vec![op.execute(&[&a[0], &a[1]])?]), &args)?;
        let grads = pb.apply(&[x.ones_like()?])?;
        for (i, g) in grads.iter().enumerate() {
            let values = g.to_vec::<f64>()?;
            if matches!(op, Primitive::Hypot) {
                for v in &values[..3] {
                    assert!((v - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-14);
                }
            } else {
                let factor = if i == 0 { 1. } else { -1. };
                assert_eq!(values[0], factor * 0.5 / f64::MAX);
                assert!((values[1] * f64::MIN_POSITIVE - factor * 0.5).abs() < 1e-14);
                assert_eq!(values[2], factor * f64::INFINITY);
            }
            assert!(values[3].is_nan());
        }
    }
    Ok(())
}

#[test]
fn binary_registry_and_empty_inputs() -> Result<()> {
    let registry = PrimitiveRegistry::new();
    for op in [Primitive::Atan2, Primitive::Hypot] {
        let spec = TensorSpec::new((), DType::F64, CPU)?;
        let inputs = [spec.clone(), spec];
        for transform in [Infer, Execute, Grad, Linearize, Jvp, Vjp, Vmap] {
            let cap = registry.query(&op, &inputs, transform)?;
            assert!(cap.supported(), "{cap:?}");
        }
        let args = [
            Tensor::zeros([0, 1], DType::F32, &CPU)?,
            Tensor::ones(3, DType::F32, &CPU)?,
        ];
        let (y, pb) = vjp_many(|a| Ok(vec![op.execute(&[&a[0], &a[1]])?]), &args)?;
        assert_eq!(y[0].dims(), [0, 3]);
        let grads = pb.apply(&y)?;
        assert_eq!(grads[0].dims(), [0, 1]);
        assert_eq!(grads[1].to_vec::<f32>()?, [0.; 3]);
    }
    Ok(())
}
