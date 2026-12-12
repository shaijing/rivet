#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, grad_wrt, no_grad, vjp},
};

const CPU: Device = Device::Cpu;

fn check(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype(), expected.dtype());
    let tol = if actual.dtype() == DType::F64 {
        1e-13
    } else {
        1e-6
    };
    for (x, y) in actual
        .to_dtype(DType::F64)?
        .to_vec::<f64>()?
        .iter()
        .zip(expected.to_dtype(DType::F64)?.to_vec::<f64>()?)
    {
        assert!((x - y).abs() <= tol * (1. + y.abs()), "{x} != {y}");
    }
    Ok(())
}

#[test]
fn addmm_noncontiguous_seed_and_shared_aliased_operands() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 2], &CPU)?
            .to_dtype(dtype)?
            .t()?;
        let g = Tensor::from_slice(&[-1f64, 3., 4., 2.], [2, 2], &CPU)?
            .to_dtype(dtype)?
            .t()?;
        let f = |t: &Tensor| t.addmm(t, t, 2., -3.);
        let (_, pb) = vjp(f, &x)?;
        let gt = g.matmul(&x.t()?)?.add(&x.t()?.matmul(&g)?)?;
        check(
            &pb.apply(&g)?,
            &gt.affine(2., 0.)?.add(&g.affine(-3., 0.)?)?,
        )?;
        let h = grad(|t| vjp(f, t)?.1.apply(&g)?.sum_all())(&x)?;
        let u = x.ones_like()?;
        check(
            &h,
            &g.matmul(&u.t()?)?
                .add(&u.t()?.matmul(&g)?)?
                .affine(2., 0.)?,
        )?;
        assert!(!no_grad(|| f(&x.require_grad()?))?.requires_grad());
    }
    Ok(())
}

#[test]
fn vector_matrix_and_outer_shapes_and_seed_derivatives() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], 2, &CPU)?;
    let y = Tensor::from_slice(&[2f64, -1., 0.5], 3, &CPU)?;
    let a = x.outer(&y)?;
    let g = Tensor::from_slice(&[-1f64, 3.], 2, &CPU)?;
    let df = grad_wrt(|p| p[0].addmv(&p[1], &p[2], 2., -1.)?.dot(&g), [2, 0, 1])?;
    let values = df(&[x.clone(), a.clone(), y.clone()])?;
    check(&values[0], &a.t()?.mv(&g)?.affine(2., 0.)?)?;
    check(&values[1], &g.neg()?)?;
    check(&values[2], &g.outer(&y)?.affine(2., 0.)?)?;
    let mix = grad(|b| grad(|t| a.addr(t, b, -2., 0.)?.sum_all())(&x)?.sum_all())(&y)?;
    assert_eq!(mix.to_vec::<f64>()?, [-4.; 3]);
    let seed_grad = grad(|seed| vjp(|t| t.outer(&y), &x)?.1.apply(seed)?.dot(&g))(&a)?;
    check(&seed_grad, &g.outer(&y)?)?;
    Ok(())
}

#[test]
fn batch_axes_and_reduction_restore_each_operand() -> Result<()> {
    let a = Tensor::ones([2, 1, 2, 3], DType::F64, &CPU)?.require_grad()?;
    let b = Tensor::ones([1, 4, 3, 2], DType::F64, &CPU)?.require_grad()?;
    for reduce in [false, true] {
        let dims: &[usize] = if reduce { &[2, 2] } else { &[2, 4, 2, 2] };
        let c = Tensor::ones(dims, DType::F64, &CPU)?.require_grad()?;
        c.batched_addmm(&a, &b, -0.5, 3., reduce)?
            .sum_all()?
            .backward()?;
        assert_eq!(a.grad()?.unwrap().to_vec::<f64>()?, [-4.; 12]);
        assert_eq!(b.grad()?.unwrap().to_vec::<f64>()?, [-2.; 24]);
        assert_eq!(
            c.grad()?.unwrap().to_vec::<f64>()?,
            vec![3.; c.elem_count()]
        );
        a.zero_grad()?;
        b.zero_grad()?;
    }
    let x = Tensor::ones([1, 4, 3], DType::F64, &CPU)?.require_grad()?;
    let c = Tensor::ones([2, 4, 2], DType::F64, &CPU)?.require_grad()?;
    c.batch_addmv(&a.t()?, &x, 2., 0.5, true)?
        .sum_all()?
        .backward()?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, [8.; 12]);
    assert_eq!(a.grad()?.unwrap().to_vec::<f64>()?, [8.; 12]);
    assert_eq!(c.grad()?.unwrap().to_vec::<f64>()?, [0.5; 16]);
    let empty = Tensor::ones([0, 2, 3], DType::F64, &CPU)?;
    let v = Tensor::ones(3, DType::F64, &CPU)?;
    let dx = grad(|t| empty.batch_mv(t, false)?.sum_all())(&v)?;
    assert_eq!(dx.to_vec::<f64>()?, [0.; 3]);
    Ok(())
}

#[test]
fn gram_projection_uses_one_triangle_and_both_matrix_occurrences() -> Result<()> {
    let a = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], [2, 3], &CPU)?;
    let g = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 2], &CPU)?;
    let expected = g.add(&g.t()?)?.matmul(&a)?;
    for transpose in [true, false] {
        let x = if transpose { a.t()? } else { a.clone() };
        let dx = if transpose {
            expected.t()?
        } else {
            expected.clone()
        };
        check(&vjp(|t| t.gram(transpose), &x)?.1.apply(&g)?, &dx)?;
        for upper in [true, false] {
            let x = x.require_grad()?;
            let c = g.require_grad()?;
            c.gram_update(&x, transpose, -2., 3., upper)?
                .backward_with(&g)?;
            check(&x.grad()?.unwrap(), &dx.affine(-2., 0.)?)?;
            assert_eq!(
                c.grad()?.unwrap().to_vec::<f64>()?,
                if upper {
                    [3., 15., 0., 12.]
                } else {
                    [3., 0., 15., 12.]
                }
            );
        }
    }
    Ok(())
}

#[test]
fn inactive_products_keep_shapes_without_payloads_and_preserve_exclusive_guards() -> Result<()> {
    let x = Tensor::full(f32::NAN, [2, 2], &CPU)?.require_grad()?;
    let b = x.detach();
    let c = Tensor::full(f32::INFINITY, [2, 2], &CPU)?.require_grad()?;
    let y = c.addmm(&x, &b, 1e-60, 0.)?;
    assert_eq!(y.detach().to_vec::<f32>()?, [0.; 4]);
    let seed = Tensor::full(f32::NAN, [2, 2], &CPU)?;
    y.backward_with(&seed)?;
    assert_eq!(c.grad()?.unwrap().to_vec::<f32>()?, [0.; 4]);
    assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, [0.; 4]);
    let k = Tensor::ones([2, 2], DType::F32, &CPU)?;
    let weak = k.weak_storage();
    let result = c.addmm(&x, &k, 0., 1.)?;
    drop(k);
    assert!(weak.upgrade().is_none());
    result.sum_all()?.backward()?;
    let mut out = Tensor::ones([2, 2], DType::F32, &CPU)?
        .try_into_exclusive()
        .unwrap();
    assert!(out.gram_update(&x, false, 1., 0., false).is_err());
    assert_eq!(out.into_tensor().to_vec::<f32>()?, [1.; 4]);
    Ok(())
}

#[test]
fn extreme_coefficients_and_gram_cotangents_scale_before_overflow() -> Result<()> {
    let small = Tensor::full(1e-308f64, [1, 1], &CPU)?;
    let large = Tensor::full(1e308f64, [1, 1], &CPU)?;
    let c = small.zeros_like()?;
    for (other, alpha) in [(&small, 1e308f64), (&large, 1e-308f64)] {
        let (_, pb) = vjp(|x| c.addmm(x, other, alpha, 0.), &c)?;
        let value = pb.apply(other)?.to_vec::<f64>()?[0];
        assert!((value / other.to_vec::<f64>()?[0] - 1.).abs() < 1e-14);
    }
    let seed = Tensor::full(f64::MAX, [1, 1], &CPU)?;
    let dx = vjp(|t| t.gram(false), &small)?.1.apply(&seed)?;
    check(&dx, &Tensor::full(2. * (f64::MAX * 1e-308), [1, 1], &CPU)?)?;
    Ok(())
}
