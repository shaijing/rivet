//! ResNet-18 on synthetic images.
//!
//! Run with `cargo run -p rivet-nn --example resnet` for inference or
//! `cargo run -p rivet-nn --example resnet -- --train` to run one SGD training step.

use rivet_core::{DType, Device, RandomKey, Result, Tensor, autograd::no_grad};
use rivet_nn::{
    Reduction, StatefulModule, cross_entropy,
    optim::{LrScheduler, Schedule, Sgd, SgdConfig},
    resnet18,
};

const DTYPE: DType = DType::F32;
const DEVICE: Device = Device::Cpu;

fn main() -> Result<()> {
    let training = std::env::args().skip(1).any(|arg| arg == "--train");
    let key = RandomKey::new(42);
    let mut model = resnet18(1000, DTYPE, &DEVICE, key.fold_in(0))?;
    model.train(training);

    // Small synthetic images keep the example quick and self-contained.
    let images = key.fold_in(1).uniform([2, 3, 32, 32], DTYPE, &DEVICE)?;
    let forward = || model.forward(&images, key.fold_in(2));
    let logits = if training {
        forward()?
    } else {
        no_grad(forward)?
    };
    assert_eq!(logits.dims(), [2, 1000]);
    println!("Logits shape: {:?}", logits.dims());

    if training {
        let targets = Tensor::from_slice(&[0i64, 1], [2], &DEVICE)?;
        let loss = cross_entropy(&logits, &targets, Reduction::Mean)?;
        let value = loss.detach().to_scalar::<f32>()?;
        assert!(value.is_finite());
        loss.backward()?;
        let grad = model.named_parameters()["conv1.weight"]
            .grad()?
            .expect("stem convolution gradient");
        let grad_norm = grad.norm()?.to_scalar::<f32>()?;
        assert!(grad_norm.is_finite() && grad_norm > 0.0);
        println!("Training loss: {value:.4}, stem gradient norm: {grad_norm:.4}");
        let mut optimizer = Sgd::new(
            0.01,
            SgdConfig {
                momentum: 0.9,
                ..Default::default()
            },
        )?;
        let mut scheduler = LrScheduler::new(
            &mut optimizer,
            Schedule::Step {
                step_size: 1,
                gamma: 0.1,
            },
        )?;
        let updated = optimizer.step(&mut model)?;
        assert!(updated > 0);
        println!(
            "Updated {updated} parameters, next LR: {}",
            scheduler.step(&mut optimizer)?
        );
    }
    Ok(())
}
