#![cfg(feature = "autograd")]
//! Public contracts shared with the installed Python extension.
use rivet_core::{Device, Result, Tensor, autograd::*};
use std::slice::from_ref;

#[test]
fn extension_contract() -> Result<()> {
    let case: serde_json::Value =
        serde_json::from_str(include_str!("../../fixtures/autograd_extensions.json")).unwrap();
    let num = |k: &str| case[k].as_f64().unwrap();
    let x = Tensor::full(num("x"), (), &Device::Cpu)?;
    let d = Tensor::full(num("direction"), (), &Device::Cpu)?;
    let check = |actual: &Tensor, field: &str| -> Result<()> {
        let v = actual.detach().reshape(())?.to_scalar::<f64>()?;
        assert!((v - num(field)).abs() < 1e-12, "{field}: {v}");
        Ok(())
    };
    let leaf = x.require_grad()?;
    let inputs = from_ref(&leaf);
    let dx = gradients_with_graph(&[leaf.square()?], inputs, &[], GradOptions::default())?
        .remove(0)
        .unwrap();
    check(&dx, "gradient")?;
    check(
        &gradients(&[dx], inputs, &[], GradOptions::default())?
            .remove(0)
            .unwrap(),
        "hessian",
    )?;
    let square = |args: &[Expr]| Ok(vec![args[0].square()?]);
    let series = [vec![d.clone(), x.zeros_like()?]];
    for (key, result) in [
        ("series", jet(square, from_ref(&x), &series, true)?),
        ("coefficients", jet2(square, from_ref(&x), &series)?),
    ] {
        let actual = result.1[0]
            .iter()
            .map(Tensor::to_scalar::<f64>)
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(case[key], serde_json::json!(actual));
    }
    check(
        &gauss_newton_product(Tensor::square, &x, &d)?,
        "metric_product",
    )?;
    check(
        &fisher_vector_product(Tensor::square, &x, &d, FisherMetric::Empirical)?,
        "metric_product",
    )?;
    check(
        sparse_jacobian(Tensor::square, &x, None, true)?.values(),
        "gradient",
    )?;
    check(
        sparse_hessian(Tensor::square, &x, None, true)?.values(),
        "hessian",
    )?;
    let sol = ode_solve(
        |_, _, p| Ok(p[0].clone()),
        &x,
        0.,
        1.,
        from_ref(&x),
        OdeOptions::default(),
    )?;
    check(&sol.value, "ode")?;
    check(
        &implicit_ridge(
            &x.reshape([1, 1])?,
            &d.reshape(1)?,
            &x,
            1024,
            SolveOptions::default(),
        )?,
        "ridge",
    )
}
