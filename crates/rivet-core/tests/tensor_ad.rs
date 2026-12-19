use std::cell::Cell;

use rivet_core::{Device, Result, Tensor, grad, jvp, linearize, value_and_grad, vjp};

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}

#[test]
fn transposition_accumulates_duplicates_and_handles_unused_inputs() -> Result<()> {
    let calls = Cell::new(0);
    let x = (scalar(3.)?, scalar(4.)?);
    let (y, map) = linearize(
        |(a, _)| {
            calls.set(calls.get() + 1);
            let b = a.mul(a)?;
            Ok([b.clone(), b, scalar(5.)?])
        },
        &x,
    )?;
    assert_eq!(y[0].to_vec::<f64>()?, [9.]);
    let dy = map.call(&x)?;
    assert_eq!(dy[0].to_vec::<f64>()?, [18.]);
    assert_eq!(dy[2].to_vec::<f64>()?, [0.]);
    let pull = map.transpose();
    for n in [1., 2.] {
        let (da, db) = pull.call(&[scalar(n)?, scalar(2.)?, scalar(1.)?])?;
        assert_eq!(da.to_vec::<f64>()?, [6. * (n + 2.)]);
        assert_eq!(db.to_vec::<f64>()?, [0.]);
    }
    assert_eq!(calls.get(), 1);
    Ok(())
}

#[test]
fn nested_transformations_differentiate_residuals_and_captures() -> Result<()> {
    let x = scalar(3.)?;
    let first = |a: &Tensor| grad(|b| b.powf(3.), a);
    let (g, h) = value_and_grad(first, &x)?;
    assert_eq!(g.to_vec::<f64>()?, [27.]);
    assert_eq!(h.to_vec::<f64>()?, [18.]);
    let (_, hv) = jvp(first, &x, &scalar(-2.)?)?;
    assert_eq!(hv.to_vec::<f64>()?, [-36.]);
    let g = grad(|a| grad(|b| a.square()?.mul(b), &x), &x)?;
    assert_eq!(g.to_vec::<f64>()?, [6.]);
    Ok(())
}

#[test]
fn broadcast_and_reduce_transpose() -> Result<()> {
    let x = Tensor::from_slice(&[1., 2., 3., 4., 5., 6f64], (2, 3), &Device::Cpu)?;
    let y = Tensor::from_slice(&[2., 3., 4f64], 3, &Device::Cpu)?;
    let (_, pull) = vjp(
        |(a, b)| a.broadcast_mul(b)?.mean_dims(&[-2], false),
        &(x, y),
    )?;
    let (da, db) = pull.call(&Tensor::full(2f64, 3, &Device::Cpu)?)?;
    assert_eq!(da.to_vec::<f64>()?, [2., 3., 4., 2., 3., 4.]);
    assert_eq!(db.to_vec::<f64>()?, [5., 7., 9.]);
    Ok(())
}

#[test]
fn invalid_seeds_and_non_scalar_grad_are_rejected() -> Result<()> {
    let x = scalar(1.)?;
    let vector = Tensor::full(1f64, 1, &Device::Cpu)?;
    assert!(jvp(Tensor::square, &x, &vector).is_err());
    assert!(grad(Tensor::square, &vector).is_err());
    assert!(grad(Tensor::square, &Tensor::full(1i32, (), &Device::Cpu)?).is_err());
    let (_, map) = linearize(Tensor::square, &x)?;
    assert!(map.call(&vector).is_err());
    assert!(map.transpose().call(&vector).is_err());
    Ok(())
}

#[test]
fn discarded_branches_release_their_residuals() -> Result<()> {
    let x = scalar(2.)?;
    let unused = scalar(9.)?;
    let weak = unused.weak_storage();
    let (_, map) = linearize(
        |a| {
            let _unused = a.mul(&unused)?;
            a.mul(a)
        },
        &x,
    )?;
    drop(unused);
    assert!(weak.upgrade().is_none());
    assert_eq!(map.call(&x)?.to_vec::<f64>()?, [8.]);
    assert_eq!(map.transpose().call(&x)?.to_vec::<f64>()?, [8.]);
    Ok(())
}

#[test]
fn registry_classifies_every_primitive() {
    use rivet_core::{JvpKind, OpKind, PRIMITIVES};
    for op in &PRIMITIVES {
        assert_eq!(
            op.jvp_kind == JvpKind::NonDifferentiable,
            op.kind == OpKind::InPlace,
            "{}",
            op.name
        );
        assert!(!op.jvp_kind.name().is_empty());
    }
}

#[test]
fn direct_binding_tracks_values_but_not_integer_indices() -> Result<()> {
    use rivet_core::{bind, primitives};
    let x = Tensor::from_slice(&[3f64, 1., 2.], 3, &Device::Cpu)?;
    let d = Tensor::from_slice(&[1f64, 2., 3.], 3, &Device::Cpu)?;
    let ((v, i), (dv, di)) = jvp(
        |a| bind(primitives::SortWithIndices, [a], (0, false)),
        &x,
        &d,
    )?;
    assert_eq!(v.to_vec::<f64>()?, [1., 2., 3.]);
    assert_eq!(dv.to_vec::<f64>()?, [2., 3., 1.]);
    assert_eq!(i.spec(), di.spec());
    assert_eq!(
        di.to_dtype(rivet_core::DType::F64)?.to_vec::<f64>()?,
        [0.; 3]
    );
    Ok(())
}

#[test]
fn random_like_draws_once_and_mutations_fail_before_writing() -> Result<()> {
    use rivet_core::{ExclusiveTensor, Generator};
    let x = Tensor::full(2f32, 3, &Device::Cpu)?;
    let mut actual = Generator::new(42);
    let mut reference = Generator::new(42);
    let (y, map) = linearize(|t| t.rand_like(&mut actual), &x)?;
    let expected = x.rand_like(&mut reference)?;
    assert_eq!(y.to_vec::<f32>()?, expected.to_vec::<f32>()?);
    assert_eq!(map.call(&x)?.to_vec::<f32>()?, [0.; 3]);
    assert_eq!(map.transpose().call(&x)?.to_vec::<f32>()?, [0.; 3]);
    assert_eq!(actual.state(), reference.state());
    let mut dst = ExclusiveTensor::copy_from_tensor(&x)?;
    assert!(
        jvp(
            |t| {
                dst.axpy(2., t)?;
                Ok(t.clone())
            },
            &x,
            &x
        )
        .is_err()
    );
    assert_eq!(
        dst.into_tensor().expect("restore tensor").to_vec::<f32>()?,
        [2.; 3]
    );
    Ok(())
}

#[test]
fn svd_reconstruction_has_identity_differential() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 3., 2., 4., 5., 0.], (3, 2), &Device::Cpu)?;
    let (_, (du, ds, dvt)) = jvp(Tensor::svd, &x, &x)?;
    let (u, s, vt) = x.svd()?;
    let d = du
        .broadcast_mul(&s)?
        .matmul(&vt)?
        .add(&u.broadcast_mul(&ds)?.matmul(&vt)?)?
        .add(&u.broadcast_mul(&s)?.matmul(&dvt)?)?;
    for (a, b) in x.to_vec::<f64>()?.iter().zip(d.to_vec::<f64>()?) {
        assert!((a - b).abs() < 1e-10);
    }
    Ok(())
}
