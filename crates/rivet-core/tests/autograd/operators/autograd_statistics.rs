#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn multiplication_polynomial_derivatives_survive_two_zeros() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 0., 3., 0.], 4, &CPU)?;
    let first = grad(Tensor::prod_all);
    assert_eq!(first(&x)?.to_vec::<f64>()?, [0.; 4]);
    assert_eq!(
        grad(|t| first(t)?.sum_all())(&x)?.to_vec::<f64>()?,
        [0., 6., 0., 6.]
    );
    let (_, pb) = vjp(|t| t.cumprod(0), &x)?;
    let seed = Tensor::from_slice(&[1f64, 2., 3., 4.], 4, &CPU)?;
    assert_eq!(pb.apply(&seed)?.to_vec::<f64>()?, [1., 22., 0., 0.]);
    assert_eq!(
        grad(|g| vjp(|t| t.cumprod(0), &x)?.1.apply(g)?.sum_all())(&seed)?.to_vec::<f64>()?,
        [1., 2., 6., 0.]
    );
    Ok(())
}

#[test]
fn variance_and_mean_both_contribute() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 3., 5., 2., 2., 2.], [2, 3], &CPU)?.require_grad()?;
    let (v, m) = x.var_mean(1)?;
    v.add(&m.mul_scalar(3f64)?)?.sum_all()?.backward()?;
    assert_eq!(
        x.grad()?.unwrap().to_vec::<f64>()?,
        [-1., 1., 3., 1., 1., 1.]
    );
    for y in [x.std(1)?, x.std_keepdim(1)?, x.std_with_correction(1, 1)?] {
        x.zero_grad()?;
        y.sum_all()?.backward()?;
        assert_eq!(
            x.grad()?.unwrap().to_vec::<f64>()?,
            [-0.5, 0., 0.5, 0., 0., 0.]
        );
    }
    for y in [x.var(1)?, x.var_keepdim(1)?, x.var_with_correction(1, 1)?] {
        x.zero_grad()?;
        y.sum_all()?.backward()?;
        assert_eq!(
            x.grad()?.unwrap().to_vec::<f64>()?,
            [-2., 0., 2., 0., 0., 0.]
        );
    }
    Ok(())
}

#[test]
fn prefix_extrema_scatter_to_the_first_tie_and_first_nan() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 1., 2., f32::NAN, 5.], 5, &CPU)?.require_grad()?;
    for ((values, ids), expected) in [
        (x.cummax(0)?, [2., 0., 1., 2., 0.]),
        (x.cummin(0)?, [3., 0., 0., 2., 0.]),
    ] {
        assert!(!ids.requires_grad());
        x.zero_grad()?;
        values.sum_all()?.backward()?;
        assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, expected);
    }
    Ok(())
}

#[test]
fn empty_products_and_invalid_variance_groups() -> Result<()> {
    let x = Tensor::zeros([2, 0, 3], DType::F64, &CPU)?.require_grad()?;
    assert!(x.var_dims(&[1], false, 0).is_err());
    assert!(x.std_dims(&[-1], true, 3).is_err());
    let p = x.prod_keepdim(1)?;
    assert_eq!(p.detach().to_vec::<f64>()?, [1.; 6]);
    p.sum_all()?.add(&x.cumprod(1)?.sum_all()?)?.backward()?;
    assert_eq!(x.grad()?.unwrap().shape(), x.shape());
    Ok(())
}

#[test]
fn scaled_statistic_groups_agree_between_forward_paths() -> Result<()> {
    let x = Tensor::from_slice(&[f64::MAX, f64::MAX, 1e15, 1e15 + 0.125], [2, 2], &CPU)?;
    let direct = x.var(1)?;
    let transposed = x.t()?.var_keepdim(0)?;
    let joint = x.var_mean(1)?.0;
    for variance in [direct, transposed, joint] {
        assert_eq!(variance.to_vec::<f64>()?, [0., 0.0078125]);
    }
    for scale in [1e300f64, 1e-300] {
        let x = Tensor::from_slice(&[scale, -scale], 2, &CPU)?;
        assert_eq!(x.std_with_correction(0, 0)?.to_scalar::<f64>()?, scale);
        let first = grad(|t| t.std_with_correction(0, 0));
        let h = Tensor::full(1e308f64, 2, &CPU)?;
        assert_eq!(grad(|t| first(t)?.dot(&h))(&x)?.to_vec::<f64>()?, [0., 0.]);
    }
    Ok(())
}

#[test]
fn repeated_and_parallel_seeds_do_not_retain_group_buffers() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 0., 3.], 3, &CPU)?;
    let weak = x.weak_storage();
    let (_, pb) = vjp(Tensor::prod_all, &x)?;
    drop(x);
    assert!(weak.upgrade().is_some());
    let old = pb.apply_scalar()?;
    std::thread::scope(|scope| {
        for g in [2., -3., 4.] {
            let pb = &pb;
            scope.spawn(move || {
                let seed = Tensor::full(g, (), &CPU).unwrap();
                assert_eq!(
                    pb.apply(&seed).unwrap().to_vec::<f64>().unwrap(),
                    [0., 6. * g, 0.]
                );
            });
        }
    });
    assert!(pb.apply(&Tensor::ones(1, DType::F64, &CPU)?).is_err());
    assert_eq!(pb.apply_scalar()?.to_vec::<f64>()?, [0., 6., 0.]);
    drop(pb);
    assert!(weak.upgrade().is_none());
    assert_eq!(old.to_vec::<f64>()?, [0., 6., 0.]);
    Ok(())
}
