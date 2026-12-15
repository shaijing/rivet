use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{TensorSpec, branch_index, make_ir},
};

fn scalar(n: f64) -> Result<Tensor> {
    Tensor::full(n, (), &Device::Cpu)
}
fn spec() -> Result<TensorSpec> {
    TensorSpec::new((), DType::F64, Device::Cpu)
}

#[test]
fn scalar_selector_is_inactive_and_singular_unused_region_is_lazy() -> Result<()> {
    let square = make_ir(|xs| Ok(vec![xs[0].square()?]), &[spec()?])?;
    let root = make_ir(|xs| Ok(vec![xs[0].sqrt()?]), &[spec()?])?;
    let p = make_ir(
        |xs| Ok(vec![xs[0].cond(&square, &root, &xs[1..])?]),
        &[spec()?, spec()?],
    )?;
    let pair = p.linearize()?;
    let inputs = [scalar(1.)?, scalar(-4.)?];
    let (y, m) = pair.run(&inputs)?;
    assert_eq!(y[0].to_scalar::<f64>()?, 16.);
    let d = [scalar(7.)?, scalar(3.)?];
    let t = m.transpose()?;
    for f in [&m, &t.transpose()?] {
        assert_eq!(f.apply(&d)?[0].to_scalar::<f64>()?, -24.);
    }
    let pull = t.apply(&[scalar(-2.)?])?;
    assert_eq!(pull[0].to_scalar::<f64>()?, 0.);
    assert_eq!(pull[1].to_scalar::<f64>()?, 16.);
    assert_eq!(p.grad()?.run(&inputs)?[1].to_scalar::<f64>()?, -8.);
    let (y, l) = pair.run(&[scalar(0.)?, scalar(4.)?])?;
    assert_eq!(y[0].to_scalar::<f64>()?, 2.);
    assert_eq!(l.apply(&d)?[0].to_scalar::<f64>()?, 0.75);
    assert_eq!(m.apply(&d)?[0].to_scalar::<f64>()?, -24.);
    Ok(())
}

#[test]
fn batched_switch_clamps_indices_and_transposes_per_lane() -> Result<()> {
    let arms = [
        make_ir(|a| Ok(vec![a[0].neg()?]), &[spec()?])?,
        make_ir(|a| Ok(vec![a[0].square()?]), &[spec()?])?,
    ];
    let lane = make_ir(
        |a| Ok(vec![a[0].switch(&arms, &a[1..])?]),
        &[spec()?, spec()?],
    )?;
    let p = lane.vmap(3, &[Some(0)], &[Some(0)])?;
    let x = Tensor::from_slice(&[2., 3., 4.], 3, &Device::Cpu)?;
    let i = Tensor::from_slice(&[-3., 1., 4.], 3, &Device::Cpu)?;
    let (y, map) = p.linearize()?.run(&[i, x])?;
    assert_eq!(y[0].to_vec::<f64>()?, [-2., 9., 16.]);
    let g = map
        .transpose()?
        .apply(&[Tensor::ones(3, DType::F64, &Device::Cpu)?])?;
    assert_eq!(g[0].to_vec::<f64>()?, [0.; 3]);
    assert_eq!(g[1].to_vec::<f64>()?, [-1., 6., 8.]);
    assert!(branch_index(&scalar(0.2)?, 2, false).is_err());
    assert_eq!(branch_index(&scalar(-1.)?, 2, true)?, 0);
    Ok(())
}

#[test]
fn shared_feature_extent_equal_to_lane_count_does_not_select_residual_elements() -> Result<()> {
    let c = Tensor::from_slice(&[2., 3.], 2, &Device::Cpu)?;
    let v = TensorSpec::of(&c);
    let a = make_ir(
        |xs| Ok(vec![xs[0].mul(&xs[0].constant(&c)?)?]),
        std::slice::from_ref(&v),
    )?;
    let b = make_ir(|xs| Ok(vec![xs[0].neg()?]), std::slice::from_ref(&v))?;
    let p = make_ir(|xs| Ok(vec![xs[0].cond(&a, &b, &xs[1..])?]), &[spec()?, v])?.vmap(
        2,
        &[Some(0)],
        &[Some(0)],
    )?;
    let inputs = [
        Tensor::from_slice(&[1., 0.], 2, &Device::Cpu)?,
        Tensor::ones([2, 2], DType::F64, &Device::Cpu)?,
    ];
    let (_, map) = p.linearize()?.run(&inputs)?;
    let expected = [2., 3., -1., -1.];
    assert_eq!(map.apply(&inputs)?[0].to_vec::<f64>()?, expected);
    assert_eq!(
        map.transpose()?.apply(&inputs[1..])?[1].to_vec::<f64>()?,
        expected
    );
    Ok(())
}

#[test]
fn concrete_callbacks_only_run_selected_arm() -> Result<()> {
    use rivet_core::autograd::{cond, switch};
    assert_eq!(
        cond(&scalar(-1.)?, || Ok(5), || panic!("dead callback"))?,
        5
    );
    let choices: Vec<fn() -> Result<i32>> = vec![|| panic!("dead callback"), || Ok(7)];
    assert_eq!(switch(&scalar(99.)?, choices)?, 7);
    Ok(())
}

#[test]
fn shared_selector_keeps_unused_lanes_out_of_results() -> Result<()> {
    let square = make_ir(|a| Ok(vec![a[1].square()?]), &[spec()?, spec()?])?;
    let forward = make_ir(|a| Ok(vec![a[1].clone()]), &[spec()?, spec()?])?;
    let lane = make_ir(
        |a| Ok(vec![a[0].cond(&square, &forward, &a[1..])?]),
        &[spec()?, spec()?, spec()?],
    )?;
    let axes = [None, Some(0), None];
    for n in [0, 2] {
        let p = lane.vmap(n, &axes, &[None])?;
        let inputs = [
            scalar(1.)?,
            Tensor::ones(n, DType::F64, &Device::Cpu)?,
            scalar(3.)?,
        ];
        assert_eq!(p.run(&inputs)?[0].to_scalar::<f64>()?, 9.);
        let g = p.grad()?.run(&inputs)?;
        assert_eq!(g[1].to_vec::<f64>()?, vec![0.; n]);
        assert_eq!(g[2].to_scalar::<f64>()?, 6.);
        let outer = p.vmap(3, &axes, &[None])?;
        let args = [
            scalar(0.)?,
            Tensor::ones([3, n], DType::F64, &Device::Cpu)?,
            scalar(3.)?,
        ];
        assert_eq!(outer.run(&args)?[0].to_scalar::<f64>()?, 3.);
        let aligned = lane.vmap(n, &axes, &[Some(0)])?;
        assert_eq!(aligned.run(&inputs)?[0].to_vec::<f64>()?, vec![9.; n]);
    }
    assert!(lane.vmap(2, &[Some(0), None, None], &[None]).is_err());
    Ok(())
}

#[test]
fn shared_switch_unions_arm_axes_and_reduces_shared_cotangents() -> Result<()> {
    let arms = [
        make_ir(|a| Ok(vec![a[0].square()?]), &[spec()?, spec()?])?,
        make_ir(|a| Ok(vec![a[1].clone()]), &[spec()?, spec()?])?,
    ];
    let lane = make_ir(
        |a| Ok(vec![a[0].switch(&arms, &a[1..])?]),
        &[spec()?, spec()?, spec()?],
    )?;
    let axes = [None, Some(0), None];
    assert!(lane.vmap(2, &axes, &[None]).is_err());
    let p = lane.vmap(2, &axes, &[Some(0)])?;
    for (i, expected, dx, dy) in [(0., [4., 9.], [4., 6.], 0.), (1., [5., 5.], [0., 0.], 2.)] {
        let inputs = [
            scalar(i)?,
            Tensor::from_slice(&[2., 3.], 2, &Device::Cpu)?,
            scalar(5.)?,
        ];
        let (y, map) = p.linearize()?.run(&inputs)?;
        assert_eq!(y[0].to_vec::<f64>()?, expected);
        let g = map
            .transpose()?
            .apply(&[Tensor::ones(2, DType::F64, &Device::Cpu)?])?;
        assert_eq!(g[1].to_vec::<f64>()?, dx);
        assert_eq!(g[2].to_scalar::<f64>()?, dy);
    }
    Ok(())
}
