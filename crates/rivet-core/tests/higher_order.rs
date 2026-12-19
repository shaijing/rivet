use std::cell::Cell;

use rivet_core::{Device, Result, Tensor, grad, hessian, jacfwd, jacrev};

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}
fn nth(f: &dyn Fn(&Tensor) -> Result<Tensor>, x: &Tensor, n: usize) -> Result<Tensor> {
    if n == 0 {
        f(x)
    } else {
        grad(|y| nth(f, y, n - 1), x)
    }
}

#[test]
fn repeated_zero_products_retain_all_factors() -> Result<()> {
    for k in 1..=4 {
        let f = |x: &Tensor| Tensor::stack(&vec![x; k], 0)?.prod_all();
        for n in 1..=4 {
            let d = nth(&f, &scalar(0.)?, n)?.to_scalar::<f64>()?;
            assert_eq!(d, if n == k { [1., 2., 6., 24.][k - 1] } else { 0. });
        }
    }
    Ok(())
}

#[test]
fn products_across_axes_and_vector_norm_at_zero_component() -> Result<()> {
    let x = Tensor::from_slice(&[0., 1., 0., 2., 3., 4f64], (3, 2), &Device::Cpu)?;
    let h = hessian(|v| v.prod_dims(&[0], false)?.sum_all(), &x)?
        .reshape((6, 6))?
        .to_vec2::<f64>()?;
    assert_eq!(h[0][2], 3.);
    assert_eq!(h[1][5], 2.);
    let v = Tensor::from_slice(&[0., 2f64], 2, &Device::Cpu)?;
    let h = hessian(|x| x.vector_norm(0, 2., false), &v)?;
    assert_eq!(h.to_vec::<f64>()?, [0.5, 0., 0., 0.]);
    Ok(())
}

#[test]
fn dense_derivatives_preserve_blocks_and_call_once() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], 2, &Device::Cpu)?;
    let p = (x, scalar(3.)?);
    let calls = Cell::new(0);
    let f = |(a, b): &(Tensor, Tensor)| {
        calls.set(calls.get() + 1);
        Ok((a.broadcast_mul(b)?, a.square()?.sum_all()?))
    };
    let ((aa, ab), (ba, bb)) = jacfwd(f, &p)?;
    assert_eq!(aa.to_vec::<f64>()?, [3., 0., 0., 3.]);
    assert_eq!(ab.to_vec::<f64>()?, [1., 2.]);
    assert_eq!(ba.to_vec::<f64>()?, [2., 4.]);
    assert_eq!(bb.to_scalar::<f64>()?, 0.);
    let ((rev, _), _) = jacrev(f, &p)?;
    assert_eq!(rev.to_vec::<f64>()?, aa.to_vec::<f64>()?);
    let (((_, ab), (ba, _)), ((aa, _), _)) = hessian(f, &p)?;
    assert_eq!(calls.get(), 3);
    assert_eq!(aa.to_vec::<f64>()?, [2., 0., 0., 2.]);
    assert_eq!(ab.to_vec::<f64>()?, [1., 0., 0., 1.]);
    assert_eq!(ba.to_vec::<f64>()?, ab.to_vec::<f64>()?);
    Ok(())
}

#[test]
fn taylor_curve_and_scaling() -> Result<()> {
    use rivet_core::{jet, jet_with_options};
    let x = scalar(2.)?;
    let series = [scalar(3.)?, scalar(4.)?, scalar(0.)?, scalar(0.)?];
    let f = |v: &Tensor| v.square();
    let (_, ds) = jet(f, &x, &series)?;
    let values = |ds: Vec<Tensor>| {
        ds.into_iter()
            .map(|t| t.to_scalar::<f64>())
            .collect::<Result<Vec<_>>>()
    };
    assert_eq!(values(ds)?, [12., 34., 72., 96.]);
    let (_, ds) = jet_with_options(f, &x, &series, false)?;
    assert_eq!(values(ds)?, [12., 25., 24., 16.]);
    let (_, ds) = jet(|x| x.powf(4.), &scalar(0.)?, &series)?;
    assert_eq!(values(ds)?, [0., 0., 0., 1944.]);
    Ok(())
}

#[test]
fn taylor_composes_with_grad_and_preserves_outer_frames() -> Result<()> {
    use rivet_core::jet;
    let x = scalar(0.3)?;
    let seeds = [scalar(1.)?, scalar(0.)?, scalar(0.)?, scalar(0.)?];
    let f = |x: &Tensor| x.sin()?.exp()?.div(&x.affine(0.3, 1.)?);
    let (_, ds) = jet(f, &x, &seeds)?;
    for (i, d) in ds.iter().enumerate() {
        assert!((d.to_scalar::<f64>()? - nth(&f, &x, i + 1)?.to_scalar::<f64>()?).abs() < 1e-10);
    }
    let d = grad(|x| Ok(jet(Tensor::sin, x, &seeds)?.1[2].clone()), &x)?;
    assert!((d.to_scalar::<f64>()? - 0.3f64.sin()).abs() < 1e-12);
    let (_, ds) = jet(|x| grad(Tensor::sin, x), &x, &seeds)?;
    assert!((ds[2].to_scalar::<f64>()? - 0.3f64.sin()).abs() < 1e-12);
    Ok(())
}

#[test]
fn jet_has_one_frame_and_static_primitive_rules() -> Result<()> {
    use rivet_core::{JetKind, OpId, TransformContext, TransformKind, jet};
    assert_eq!(OpId::Sin.primitive().jet_kind, JetKind::Recurrence);
    assert_eq!(OpId::Matmul.primitive().jet_kind, JetKind::Bilinear);
    assert_eq!(OpId::ProdAll.primitive().jet_kind, JetKind::Recurrence);
    let x = scalar(1.)?;
    let mut terms = vec![scalar(0.)?; 8];
    terms[0] = scalar(1.)?;
    let mut escaped = None;
    let (_, derivatives) = jet(
        |t| {
            let frame = TransformContext::current().unwrap();
            assert_eq!(frame.kind, TransformKind::Jet);
            assert_eq!(TransformContext::depth(), 1);
            assert_eq!(t.trace_frame(), Some(frame));
            assert!(!t.primal()?.is_tracer());
            let y = t.exp()?;
            assert_eq!(y.trace_frame(), Some(frame));
            escaped = Some(y.clone());
            Ok(y)
        },
        &x,
        &terms,
    )?;
    assert!(TransformContext::current().is_none());
    assert!(escaped.unwrap().sin().is_err());
    for t in derivatives {
        assert!(!t.is_tracer());
        assert!((t.to_scalar::<f64>()? - std::f64::consts::E).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn jet_determinant_at_rank_loss_and_mixed_power() -> Result<()> {
    use rivet_core::{DType, jet};
    let zero = Tensor::zeros((4, 4), DType::F64, &Device::Cpu)?;
    let eye = Tensor::eye(4, 4, 0, DType::F64, &Device::Cpu)?;
    let (_, ds) = jet(
        Tensor::det,
        &zero,
        &[eye, zero.clone(), zero.clone(), zero.clone()],
    )?;
    for (term, expected) in ds.iter().zip([0., 0., 0., 24.]) {
        assert_eq!(term.to_scalar::<f64>()?, expected);
    }

    // d/dp d^k/dx^k x^p at p=0 equals the kth derivative of log(x).
    let series = [scalar(1.)?, scalar(0.)?, scalar(0.)?, scalar(0.)?];
    for (i, expected) in [0.5, -0.25, 0.25, -0.375].into_iter().enumerate() {
        let mixed = grad(
            |p| Ok(jet(|x| x.pow(p), &scalar(2.)?, &series)?.1[i].clone()),
            &scalar(0.)?,
        )?;
        assert!((mixed.to_scalar::<f64>()? - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn symbolic_zeros_and_unscaled_high_orders() -> Result<()> {
    use rivet_core::{jet_sparse, jet_with_options};
    let x = scalar(2.)?;
    let mut series = vec![vec![None, None]; 200];
    series[99][0] = Some(scalar(1.)?);
    let (_, out) = jet_sparse(
        |(a, b): &(Tensor, Tensor)| {
            assert!(a.is_tracer());
            assert!(!b.is_tracer());
            a.square()?.add(b)
        },
        &(x.clone(), x.clone()),
        &series,
        false,
    )?;
    assert_eq!(out[99].to_scalar::<f64>()?, 4.);
    assert_eq!(out[199].to_scalar::<f64>()?, 1.);
    assert_eq!(out[0].id(), out[198].id());
    let mut terms = vec![scalar(0.)?; 200];
    terms[99] = scalar(1.)?;
    let (_, dense) = jet_with_options(Tensor::square, &x, &terms, false)?;
    for (a, b) in dense.iter().zip(out) {
        assert_eq!(a.to_scalar::<f64>()?, b.to_scalar::<f64>()?);
    }
    assert!(jet_sparse(Tensor::square, &x, &[vec![]], false).is_err());
    Ok(())
}
