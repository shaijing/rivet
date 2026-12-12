#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{
        Tree, grad, linear_transpose, linear_transpose_many, linear_transpose_tree, linearize,
        linearize_many,
    },
};
fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}

#[test]
fn shared_plan_and_repeated_roots() -> Result<()> {
    let mut calls = 0;
    let (_, lin) = linearize_many(
        |xs| {
            calls += 1;
            let z = xs[0].mul(&xs[1])?;
            Ok(vec![z.clone(), z, scalar(1.)?])
        },
        &[scalar(2.)?, scalar(3.)?, scalar(4.)?],
    )?;
    assert!(lin.transpose(&[]).is_err());
    assert!(lin.transpose_one(&scalar(1.)?).is_err());
    std::thread::scope(|scope| {
        let handles = (1..=8)
            .map(|i| {
                let l = &lin;
                scope.spawn(move || -> Result<()> {
                    let v = i as f64;
                    let tangent = l.apply(&[scalar(v)?, scalar(1.)?, scalar(0.)?])?;
                    let g = l.transpose(&[scalar(1.)?, scalar(v)?, scalar(7.)?])?;
                    let read = |t: &Tensor| t.to_scalar::<f64>();
                    assert_eq!(read(&tangent[0])?, 3. * v + 2.);
                    assert_eq!(read(&tangent[2])?, 0.);
                    assert_eq!(read(&g[2])?, 0.);
                    assert_eq!(
                        read(&tangent[0])? + v * read(&tangent[1])?,
                        v * read(&g[0])? + read(&g[1])?
                    );
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        for handle in handles {
            handle.join().unwrap()?;
        }
        Ok::<_, rivet_core::Error>(())
    })?;
    assert_eq!(calls, 1);
    Ok(())
}

#[test]
fn transpose_is_differentiable_in_coefficients_and_cotangents() -> Result<()> {
    let x = scalar(2.)?;
    let f = |a: &Tensor| {
        let transpose = linear_transpose(|t| t.mul(a), &scalar(0.)?)?;
        transpose(a)
    };
    assert_eq!(grad(f)(&x)?.to_scalar::<f64>()?, 4.);
    let (_, linear) = linearize(Tensor::sin, &x)?;
    for value in [
        grad(|g| linear.transpose_one(g))(&x)?,
        grad(|v| linear.apply_one(v))(&x)?,
    ] {
        assert!((value.to_scalar::<f64>()? - 2f64.cos()).abs() < 1e-13);
    }
    let mixed = grad(|a| {
        let (_, l) = linearize(|t| t.powf(3.), a)?;
        grad(|g| l.transpose_one(g))(a)
    });
    assert_eq!(mixed(&x)?.to_scalar::<f64>()?, 12.);
    Ok(())
}

#[test]
fn linear_map_multi_and_tree() -> Result<()> {
    let x = scalar(2.)?;
    let map = linear_transpose_many(|p| Ok(vec![p[0].sub(&p[1])?]), &[x.clone(), x.clone()])?;
    let g = map(std::slice::from_ref(&x))?;
    assert_eq!(g[1].to_scalar::<f64>()?, -2.);
    let adjoint = linear_transpose_tree(
        |p| {
            let Tree::List(v) = p else { unreachable!() };
            Ok(Tree::Tuple(vec![v[0].clone(), v[0].clone()]))
        },
        Tree::List(vec![Tree::Leaf(x.clone())]),
    )?;
    let Tree::List(g) = adjoint(&Tree::Tuple(vec![Tree::Leaf(x.clone()), Tree::Leaf(x)]))? else {
        unreachable!()
    };
    let Tree::Leaf(v) = &g[0] else { unreachable!() };
    assert_eq!(v.to_scalar::<f64>()?, 4.);
    Ok(())
}
