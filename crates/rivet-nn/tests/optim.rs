use rivet_core::{DType, Device, RandomKey, Result, Tensor};
use rivet_nn::{
    Linear, Module, Sequential, StatefulModule,
    optim::{LrScheduler, Schedule, Sgd, SgdConfig},
};

#[test]
fn sgd_updates_a_shared_leaf_once_and_preserves_aliases() -> Result<()> {
    let key = RandomKey::new(42);
    let mut layer = Linear::new(1, 1, false, DType::F64, &Device::Cpu, key)?;
    layer.weight = Tensor::full(2.0f64, [1, 1], &Device::Cpu)?.require_grad()?;
    let mut model = Sequential::new();
    model.add("first", layer.clone())?;
    model.add("second", layer)?;
    let input = Tensor::ones([1, 1], DType::F64, &Device::Cpu)?;
    let mut optim = Sgd::new(0.1, SgdConfig::default())?;

    model.forward(&input, key)?.sum_all()?.backward()?;
    assert_eq!(optim.step(&mut model)?, 1);
    let params = model.named_parameters();
    assert_eq!(params["first.weight"].id(), params["second.weight"].id());
    assert_eq!(params["first.weight"].detach().to_vec2::<f64>()?, [[1.6]]);
    assert_eq!(optim.step(&mut model)?, 0);
    Ok(())
}

#[test]
fn momentum_ignores_dampening_on_the_first_update() -> Result<()> {
    let cpu = &Device::Cpu;
    let key = RandomKey::new(42);
    let mut layer = Linear::new(1, 1, false, DType::F64, cpu, key)?;
    layer.weight = Tensor::full(2.0f64, [1, 1], cpu)?.require_grad()?;
    let input = Tensor::full(1.0f64, [1, 1], cpu)?;
    let mut optim = Sgd::new(
        0.1,
        SgdConfig {
            momentum: 0.9,
            dampening: 0.2,
            weight_decay: 0.5,
            nesterov: false,
        },
    )?;

    layer.forward(&input)?.sum_all()?.backward()?;
    optim.zero_grad(&layer)?;
    assert_eq!(optim.step(&mut layer)?, 0);
    for expected in [1.8, 1.468] {
        layer.forward(&input)?.sum_all()?.backward()?;
        assert_eq!(optim.step(&mut layer)?, 1);
        let weight = layer.weight.detach().to_vec2::<f64>()?[0][0];
        assert!((weight - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn schedules_apply_step_zero_and_validate_updates() -> Result<()> {
    let mut optim = Sgd::new(1.0, SgdConfig::default())?;
    let mut scheduler = LrScheduler::new(
        &mut optim,
        Schedule::MultiStep {
            milestones: vec![0, 2, 2],
            gamma: 0.5,
        },
    )?;
    assert_eq!(optim.lr(), 0.5);
    assert_eq!(scheduler.step(&mut optim)?, 0.5);
    assert_eq!(scheduler.step(&mut optim)?, 0.125);
    assert_eq!(scheduler.set_step(&mut optim, 0)?, 0.5);
    assert_eq!(scheduler.step_index(), 0);

    let mut optim = Sgd::new(2.0, SgdConfig::default())?;
    let mut scheduler = LrScheduler::new(&mut optim, Schedule::Exponential { gamma: f64::MAX })?;
    assert!(scheduler.step(&mut optim).is_err());
    assert_eq!(scheduler.step_index(), 0);
    assert_eq!(scheduler.last_lr(), 2.0);
    assert_eq!(optim.lr(), 2.0);
    Ok(())
}
