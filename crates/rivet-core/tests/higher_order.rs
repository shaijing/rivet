use rivet_core::{Device, Result, Tensor, grad, hessian, jacfwd, jacrev};
use std::cell::Cell;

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
