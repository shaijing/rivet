#![cfg(feature = "autograd")]
use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, TensorSpec, grad_wrt, jvp_many, linearize_many, make_ir,
        value_and_grad_wrt, vjp_many,
    },
};
use serde_json::Value;
use std::cell::Cell;

fn cases() -> Value {
    serde_json::from_str(include_str!("fixtures/direct_ad.json")).unwrap()
}
fn scalar(v: f64) -> Result<Tensor> {
    Tensor::full(v, (), &Device::Cpu)
}
fn array(data: &Value) -> Result<Tensor> {
    let rows = data.as_array().unwrap();
    if rows[0].is_array() {
        let values: Vec<Vec<f64>> = serde_json::from_value(data.clone()).unwrap();
        Tensor::from_vec(
            values.into_iter().flatten().collect(),
            [rows.len(), rows[0].as_array().unwrap().len()],
            &Device::Cpu,
        )
    } else {
        let values: Vec<f64> = serde_json::from_value(data.clone()).unwrap();
        Tensor::from_vec(values, rows.len(), &Device::Cpu)
    }
}
fn check(t: &Tensor, expected: &Value, factor: f64) -> Result<()> {
    let reference = array(expected)?;
    assert_eq!(t.shape(), reference.shape());
    assert_eq!(t.dtype().name(), "float64");
    assert!(t.device().is_cpu());
    assert_eq!(
        t.to_vec::<f64>()?,
        reference
            .to_vec::<f64>()?
            .iter()
            .map(|x| x * factor)
            .collect::<Vec<_>>()
    );
    Ok(())
}
fn loss(p: &[Tensor]) -> Result<Tensor> {
    let z = p[0].broadcast_add(&p[1])?;
    z.mul(&z)?.sum_all()
}
fn function(p: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![loss(p)?])
}
fn mismatch<T>(r: Result<T>) {
    assert!(matches!(r,Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::SeedMismatch));
}

#[test]
fn analytic_oracle() -> Result<()> {
    let c = cases();
    let mut y = 0.;
    let mut dy = 0.;
    let mut inner = 0.;
    let mut bias = [0.; 2];
    for i in 0..2 {
        for (j, db) in bias.iter_mut().enumerate() {
            let z = c["x"][i][j].as_f64().unwrap() + c["b"][j].as_f64().unwrap();
            let dx = c["dx"][i][j].as_f64().unwrap();
            let dz = dx + c["db"][j].as_f64().unwrap();
            assert_eq!(z, c["z"][i][j].as_f64().unwrap());
            assert_eq!(dz, c["dz"][i][j].as_f64().unwrap());
            y += z * z;
            dy += 2. * z * dz;
            *db += 4. * z;
            assert_eq!(4. * z, c["cx"][i][j].as_f64().unwrap());
            inner += 4. * z * dx;
        }
    }
    for (j, b) in bias.iter().enumerate() {
        assert_eq!(*b, c["cb"][j].as_f64().unwrap());
        inner += b * c["db"][j].as_f64().unwrap();
    }
    assert_eq!(y, c["y"].as_f64().unwrap());
    assert_eq!(dy, c["dy"].as_f64().unwrap());
    assert_eq!(inner, 2. * dy);
    assert_eq!(inner, c["inner"].as_f64().unwrap());
    Ok(())
}

#[test]
fn reusable_maps_and_old_slots() -> Result<()> {
    let c = cases();
    let inputs = ["x", "b", "unused"]
        .map(|k| array(&c[k])?.require_grad())
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let dirs = [array(&c["dx"])?, array(&c["db"])?, inputs[2].detach()];
    for p in &inputs {
        p.sum_all()?.backward()?;
    }
    let old = inputs
        .iter()
        .map(|t| t.grad().map(|g| g.unwrap().id()))
        .collect::<Result<Vec<_>>>()?;
    let calls = Cell::new(0);
    let f = |xs: &[Tensor]| {
        calls.set(calls.get() + 1);
        function(xs)
    };
    let (y, l) = linearize_many(f, &inputs)?;
    assert_eq!(y[0].to_scalar::<f64>()?, 30.);
    for _ in 0..2 {
        assert_eq!(l.apply(&dirs)?[0].to_scalar::<f64>()?, 22.);
    }
    assert_eq!(calls.get(), 1);
    assert_eq!(
        jvp_many(function, &inputs, &dirs)?.1[0].to_scalar::<f64>()?,
        22.
    );
    let (_, pull) = vjp_many(f, &inputs)?;
    mismatch(pull.apply(&[array(&c["bad_seed"])?]));
    for s in c["seeds"].as_array().unwrap() {
        let scale = s.as_f64().unwrap();
        let g = pull.apply(&[scalar(scale)?])?;
        check(&g[0], &c["cx"], scale / 2.)?;
        check(&g[1], &c["cb"], scale / 2.)?;
        check(&g[2], &c["unused"], 0.)?;
    }
    assert_eq!(calls.get(), 2);
    let mut new = inputs.clone();
    new[1] = array(&c["other_b"])?;
    let (new_y, new_pull) = vjp_many(function, &new)?;
    assert_eq!(new_y[0].to_scalar::<f64>()?, 54.);
    check(&new_pull.apply(&[scalar(2.)?])?[1], &c["other_cb"], 1.)?;
    check(&pull.apply(&[scalar(2.)?])?[1], &c["cb"], 1.)?;
    let (value, g) = value_and_grad_wrt(loss, [0, 1, 2])?(&inputs)?;
    assert_eq!(value.to_scalar::<f64>()?, 30.);
    check(&g[0], &c["cx"], 0.5)?;
    check(&g[1], &c["cb"], 0.5)?;
    check(&g[2], &c["unused"], 0.)?;
    let x = &inputs[0];
    for part in grad_wrt(|args| args[0].mul(&args[1])?.sum_all(), [0, 1])?(&[x.clone(), x.clone()])?
    {
        check(&part, &c["x"], 1.)?;
    }
    for (p, id) in inputs.iter().zip(old) {
        assert_eq!(p.grad()?.unwrap().id(), id);
    }
    Ok(())
}

#[test]
fn ssa_and_training() -> Result<()> {
    let c = cases();
    let mut xs = vec![array(&c["x"])?, array(&c["b"])?, array(&c["unused"])?];
    let p = make_ir(
        |a| Ok(vec![a[0].add(&a[1])?.square()?.sum_all()?]),
        &xs.iter().map(TensorSpec::of).collect::<Vec<_>>(),
    )?;
    assert_eq!(p.run(&xs)?[0].to_scalar::<f64>()?, 30.);
    let mut args = xs.clone();
    args.extend([array(&c["dx"])?, array(&c["db"])?, xs[2].clone()]);
    assert_eq!(p.jvp()?.run(&args)?[1].to_scalar::<f64>()?, 22.);
    let mut args = xs.clone();
    args.push(scalar(2.)?);
    let g = p.vjp()?.run(&args)?;
    check(&g[0], &c["cx"], 1.)?;
    check(&g[1], &c["cb"], 1.)?;
    check(&g[2], &c["unused"], 0.)?;
    xs[0] = xs[0].require_grad()?;
    xs[1] = xs[1].require_grad()?;
    for n in 1..=2 {
        let y = loss(&xs)?;
        mismatch(y.backward_with(&array(&c["bad_seed"])?));
        for (i, k) in ["cx", "cb"].iter().enumerate() {
            if n == 1 {
                assert!(xs[i].grad()?.is_none());
            } else {
                check(&xs[i].grad()?.unwrap(), &c[*k], 0.5)?;
            }
        }
        y.backward()?;
        check(&xs[0].grad()?.unwrap(), &c["cx"], n as f64 / 2.)?;
        check(&xs[1].grad()?.unwrap(), &c["cb"], n as f64 / 2.)?;
    }
    let snapshot = xs[0].grad()?.unwrap();
    for t in &xs[..2] {
        t.zero_grad()?;
        assert!(t.grad()?.is_none());
    }
    check(&snapshot, &c["cx"], 1.)
}
