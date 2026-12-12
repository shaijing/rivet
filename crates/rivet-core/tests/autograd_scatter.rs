#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{grad, grad_wrt, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn duplicate_destinations_and_aliased_views() -> Result<()> {
    let ids = Tensor::from_slice(&[2i64, 1, 0, 1, 2, 0], [3, 2], &CPU)?.t()?;
    let g = Tensor::from_slice(&[1f64, 4., 2., 5., 3., 6.], [3, 2], &CPU)?.t()?;
    let a = Tensor::zeros([2, 3], DType::F64, &CPU)?.require_grad()?;
    let b = g.require_grad()?;
    a.scatter(&ids, &b, 1)?.backward_with(&g)?;
    assert_eq!(
        a.grad()?.unwrap().to_vec::<f64>()?,
        [0., 2., 0., 0., 0., 6.]
    );
    assert_eq!(
        b.grad()?.unwrap().to_vec::<f64>()?,
        [0., 1., 3., 0., 5., 4.]
    );
    assert!(ids.grad()?.is_none());
    let snapshot = a.grad()?.unwrap();
    a.zero_grad()?;
    b.zero_grad()?;
    a.scatter_add(&ids, &b, 1)?.backward_with(&g)?;
    assert_eq!(a.grad()?.unwrap().to_vec::<f64>()?, g.to_vec::<f64>()?);
    assert_eq!(
        b.grad()?.unwrap().to_vec::<f64>()?,
        [3., 1., 3., 5., 5., 4.]
    );
    assert_eq!(snapshot.to_vec::<f64>()?, [0., 2., 0., 0., 0., 6.]);
    let (_, pb) = vjp(|x| x.scatter(&ids, x, 1), &a)?;
    assert_eq!(pb.apply(&g)?.to_vec::<f64>()?, [0., 3., 3., 0., 5., 10.]);
    assert!(!no_grad(|| a.scatter(&ids, &b, 1))?.requires_grad());
    Ok(())
}

#[test]
fn additive_and_overwrite_pullbacks_retain_outer_seeds() -> Result<()> {
    let base = Tensor::zeros(3, DType::F64, &CPU)?;
    let ids = Tensor::from_slice(&[2i32, 1, 2], 3, &CPU)?;
    let source = Tensor::from_slice(&[5f64, 3., 4.], 3, &CPU)?;
    let direction = Tensor::from_slice(&[2f64, 5., 7.], 3, &CPU)?;
    for (add, expected) in [(true, [0., 5., 9.]), (false, [0., 5., 7.])] {
        let f = |s: &Tensor| {
            if add {
                base.scatter_add(&ids, s, 0)
            } else {
                base.scatter(&ids, s, 0)
            }
        };
        let projected = grad(|seed| vjp(f, &source)?.1.apply(seed)?.dot(&direction))(&base)?;
        assert_eq!(projected.to_vec::<f64>()?, expected);
        let loss = |s: &Tensor| f(s)?.square()?.sum_all();
        let hv = grad(|s| grad(loss)(s)?.dot(&direction))(&source)?;
        assert_eq!(
            hv.to_vec::<f64>()?,
            if add { [18., 10., 18.] } else { [0., 10., 14.] }
        );
    }
    let df = grad_wrt(
        |xs| xs[0].index_add(&ids, &xs[1], 0)?.square()?.sum_all(),
        [1],
    )?;
    let second = grad_wrt(|xs| df(xs)?[0].dot(&direction), [0])?;
    assert_eq!(second(&[base, source])?[0].to_vec::<f64>()?, [0., 10., 18.]);
    Ok(())
}

#[test]
fn overwrite_masks_do_not_pass_nonfinite_values_to_discarded_sources() -> Result<()> {
    let ids = Tensor::from_slice(&[1u8, 1, 2], 3, &CPU)?;
    let x = Tensor::ones(3, DType::F32, &CPU)?.require_grad()?;
    let s = Tensor::zeros(3, DType::F32, &CPU)?.require_grad()?;
    x.scatter(&ids, &s, 0)?.backward_with(&Tensor::from_slice(
        &[f32::INFINITY, f32::NAN, 2.],
        3,
        &CPU,
    )?)?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, [f32::INFINITY, 0., 0.]);
    let ds = s.grad()?.unwrap().to_vec::<f32>()?;
    assert_eq!(ds[0], 0.);
    assert!(ds[1].is_nan());
    assert_eq!(ds[2], 2.);
    let invalid = Tensor::from_slice(&[1i64, -1, 0], 3, &CPU)?;
    assert!(matches!(
        x.scatter(&invalid, &s, 0),
        Err(Error::NegativeIndex { op: "scatter", .. })
    ));
    let bad = Tensor::from_slice(&[1u32, 3, 0], 3, &CPU)?;
    assert!(matches!(
        x.scatter_add(&bad, &s, 0),
        Err(Error::InvalidIndex {
            op: "scatter_add",
            ..
        })
    ));
    assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, [f32::INFINITY, 0., 0.]);
    Ok(())
}

#[test]
fn slice_scatter_broadcast_and_overlapping_storage() -> Result<()> {
    let x = Tensor::ones([3, 3], DType::F64, &CPU)?;
    let s = Tensor::full(3f64, (), &CPU)?;
    let g = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6., 7., 8., 9.], [3, 3], &CPU)?;
    let f = |p: &[Tensor]| p[0].slice_scatter0(&p[1], 1)?.mul(&g)?.sum_all();
    let grads = grad_wrt(f, [1, 0])?(&[x.clone(), s])?;
    assert_eq!(grads[0].to_scalar::<f64>()?, 15.);
    assert_eq!(
        grads[1].to_vec::<f64>()?,
        [1., 2., 3., 0., 0., 0., 7., 8., 9.]
    );
    let (_, pb) = vjp(|t| t.slice_scatter(&t.narrow(1, 0, 2)?, 1, 1), &x)?;
    assert_eq!(
        pb.apply(&g)?.to_vec::<f64>()?,
        [3., 3., 0., 9., 6., 0., 15., 9., 0.]
    );
    let empty = Tensor::zeros([3, 0], DType::F64, &CPU)?;
    assert_eq!(
        grad(|t| t.slice_scatter(&empty, 1, 3)?.sum_all())(&x)?.to_vec::<f64>()?,
        [1.; 9]
    );
    Ok(())
}

#[test]
fn addition_retains_only_indices_needed_for_source_gradients() -> Result<()> {
    let base = Tensor::ones(3, DType::F64, &CPU)?.require_grad()?;
    let source = Tensor::ones(3, DType::F64, &CPU)?;
    let ids = Tensor::from_slice(&[0i16, 0, 1], 3, &CPU)?;
    let weak = ids.weak_storage();
    let out = base.index_add(&ids, &source, 0)?;
    drop(ids);
    assert!(weak.upgrade().is_none());
    out.sum_all()?.backward()?;
    assert_eq!(base.grad()?.unwrap().to_vec::<f64>()?, [1.; 3]);
    let ids = Tensor::from_slice(&[0i16, 0, 1], 3, &CPU)?;
    let weak = ids.weak_storage();
    let (_, pb) = vjp(|s| base.scatter_add(&ids, s, 0), &source)?;
    drop(ids);
    assert!(weak.upgrade().is_some());
    assert!(pb.apply_scalar().is_err());
    assert_eq!(pb.apply(&source)?.to_vec::<f64>()?, [1.; 3]);
    drop(pb);
    assert!(weak.upgrade().is_none());
    Ok(())
}
