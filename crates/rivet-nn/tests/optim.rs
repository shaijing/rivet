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

#[cfg(feature = "nvidia-cuda")]
#[test]
fn cuda_sgd_fuses_one_update_and_matches_cpu() -> Result<()> {
    let device = Device::cuda(0)?;
    let Device::Cuda(gpu) = &device else {
        unreachable!()
    };
    let cpu = &Device::Cpu;
    let key = RandomKey::new(42);
    let values = Tensor::from_slice(&[0.2f64, -0.5, 0.7, 1.0, -0.6, 0.3], [2, 3], cpu)?;
    for dtype in [DType::F32, DType::F64] {
        for (momentum, dampening, nesterov) in
            [(0.0, 0.0, false), (0.9, 0.2, false), (0.9, 0.0, true)]
        {
            let config = SgdConfig {
                momentum,
                dampening,
                weight_decay: 0.03,
                nesterov,
            };
            let mut cpu_sgd = Sgd::new(0.1, config)?;
            let mut gpu_sgd = Sgd::new(0.1, config)?;
            let mut cpu_layer = Linear::new(2, 3, false, dtype, cpu, key)?;
            let mut gpu_layer = Linear::new(2, 3, false, dtype, &device, key)?;
            let values = values.to_dtype(dtype)?;
            cpu_layer.weight = values.t()?.require_grad()?;
            gpu_layer.weight = values.to_device(&device)?.t()?.require_grad()?;
            let data = Tensor::ones([4, 2], dtype, cpu)?;
            let gpu_data = data.to_device(&device)?;

            for _ in 0..3 {
                cpu_layer.forward(&data)?.square()?.sum_all()?.backward()?;
                gpu_layer
                    .forward(&gpu_data)?
                    .square()?
                    .sum_all()?
                    .backward()?;
                cpu_sgd.step(&mut cpu_layer)?;
                let start = gpu.stats().kernels;
                assert_eq!(gpu_sgd.step(&mut gpu_layer)?, 1);
                assert_eq!(gpu.stats().kernels - start, 1);
                let expected = cpu_layer
                    .weight
                    .detach()
                    .to_dtype(DType::F64)?
                    .to_vec::<f64>()?;
                let actual = gpu_layer
                    .weight
                    .detach()
                    .to_device(cpu)?
                    .to_dtype(DType::F64)?
                    .to_vec::<f64>()?;
                for (actual, expected) in actual.iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() < if dtype == DType::F32 { 1e-6 } else { 1e-12 }
                    );
                }
            }
        }
    }
    Ok(())
}
