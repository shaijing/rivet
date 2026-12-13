//! Train and evaluate a ResNet-18 on CIFAR-10 with Rivet's data pipeline.
//!
//! `cargo run --release -p rivet-nn --example resnet -- --help` lists options.
//! CIFAR-10 uses Rivet's default dataset cache. Use `--offline` to avoid downloads.
//! For a quick end-to-end run, add `--batch-size 4 --max-train-batches 2
//! --max-test-batches 2`. For CUDA, enable `--features nvidia-cuda` before
//! the Cargo argument separator and pass `--device cuda:0` to the example.
//! Generate the CUDA kernel PTX first, as described in
//! `docs/autograd/cuda_runtime.md`.

use std::{error::Error, io, path::PathBuf, time::Instant};

use clap::Parser;
use rivet_core::{DType, Device, RandomKey, Tensor, autograd::no_grad};
use rivet_data::DatasetLoadResult;
use rivet_nn::{
    Reduction, Sequential, StatefulModule, cross_entropy,
    optim::{LrScheduler, Schedule, Sgd, SgdConfig},
    resnet18,
};
use rivet_vision::{
    ImageBatch, ImageDataLoader, ImagePipeline, ImageSource,
    api::{LoadDatasetOptions, load_dataset},
};

type ExampleResult<T> = Result<T, Box<dyn Error>>;

const MEAN: [f32; 3] = [0.4914, 0.4822, 0.4465];
const STD: [f32; 3] = [0.2470, 0.2435, 0.2616];

#[derive(Parser)]
#[command(about = "Train and evaluate ResNet-18 on CIFAR-10")]
struct Args {
    /// Use only local or cached dataset files.
    #[arg(long)]
    offline: bool,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    epochs: u64,
    #[arg(long, default_value_t = 32)]
    batch_size: usize,
    #[arg(long, default_value_t = 4)]
    workers: usize,
    /// Compute device. CUDA requires the nvidia-cuda feature.
    #[arg(long, default_value = "cpu")]
    device: String,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 0.01)]
    lr: f64,
    /// Decay the learning rate by 0.1 after this many epochs.
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u64).range(1..))]
    lr_step_size: u64,
    /// Limit training batches per epoch for a smoke run.
    #[arg(long)]
    max_train_batches: Option<usize>,
    /// Limit test batches per epoch for a smoke run.
    #[arg(long)]
    max_test_batches: Option<usize>,
    /// Write the final model weights and buffers as a safetensors file.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
}

fn load_splits(offline: bool) -> ExampleResult<(ImageSource, ImageSource)> {
    // Reuse the same prepared CIFAR-10 cache as the other Rivet examples.
    // For a cold cache, the Hub source can be prepared by the Rust loader.
    let cached = load_dataset(
        "torch:CIFAR10",
        &LoadDatasetOptions {
            offline: true,
            ..Default::default()
        },
    );
    let loaded = cached.or_else(|cache_error| {
        load_dataset(
            "hf:uoft-cs/cifar10",
            &LoadDatasetOptions { offline, image_column: "img".into(), ..Default::default() },
        )
        .map_err(|hub_error| io::Error::other(format!(
            "could not load CIFAR-10 from the Rivet cache ({cache_error}) or the Hub source ({hub_error})"
        )))
    })?;
    let DatasetLoadResult::Bundle(bundle) = loaded else {
        return Err(
            io::Error::other("expected a CIFAR-10 bundle with train and test splits").into(),
        );
    };
    let split = |name| {
        bundle
            .split(name)
            .ok_or_else(|| io::Error::other(format!("CIFAR-10 bundle is missing the {name} split")))
    };
    Ok((split("train")?, split("test")?))
}

fn data_loader(
    dataset: &ImageSource,
    args: &Args,
    epoch: u64,
    training: bool,
) -> ExampleResult<ImageDataLoader> {
    let mut pipeline = ImagePipeline::from_source(dataset.clone()).seed(args.seed);
    let batch_limit = if training {
        pipeline = pipeline.epoch(epoch).shuffle(args.seed);
        args.max_train_batches
    } else {
        args.max_test_batches
    };

    let samples = batch_limit.map_or(dataset.len(), |limit| {
        dataset.len().min(limit.saturating_mul(args.batch_size))
    });
    if samples < if training { 2 } else { 1 } {
        return Err(io::Error::other("not enough samples for a batch").into());
    }
    if samples < dataset.len() {
        pipeline = pipeline.take(samples);
    }
    if matches!(dataset, ImageSource::Encoded(_)) {
        pipeline = pipeline.decode_image();
    }
    if training {
        pipeline = pipeline.random_crop(32, 32, 4).random_horizontal_flip(0.5);
    }
    // At the last ResNet stage a 32x32 input has one spatial value per
    // channel. BatchNorm needs at least two values in training mode.
    let drop_last = training && samples % args.batch_size == 1;
    Ok(pipeline
        .normalize(MEAN.to_vec(), STD.to_vec())
        .hwc_to_chw()
        .workers(args.workers)
        .prefetch_batches(2)
        .batch(args.batch_size, drop_last)
        .compile()?)
}

#[derive(Default)]
struct Metrics {
    loss_sum: f64,
    correct: i64,
    samples: usize,
    batches: usize,
}

impl Metrics {
    fn record(&mut self, logits: &Tensor, targets: &Tensor, loss: &Tensor) -> ExampleResult<()> {
        let samples = targets.elem_count();
        let loss = loss.detach().to_device(&Device::Cpu)?.to_scalar::<f32>()?;
        if !loss.is_finite() {
            return Err(io::Error::other("cross-entropy loss became non-finite").into());
        }
        let correct = logits
            .detach()
            .argmax(1)?
            .to_device(&Device::Cpu)?
            .eq(targets)?
            .to_dtype(DType::I64)?
            .sum_all()?
            .to_scalar::<i64>()?;
        self.loss_sum += f64::from(loss) * samples as f64;
        self.correct += correct;
        self.samples += samples;
        self.batches += 1;
        Ok(())
    }

    fn accuracy(&self) -> f64 {
        self.correct as f64 / self.samples as f64
    }

    fn report(&self, split: &str) {
        println!(
            "  {split:5} loss {:.4}  accuracy {:5.2}%  {} samples  {} batches",
            self.loss_sum / self.samples as f64,
            100.0 * self.accuracy(),
            self.samples,
            self.batches,
        );
    }
}

fn run_split(
    model: &mut Sequential,
    loader: &mut ImageDataLoader,
    key: RandomKey,
    device: &Device,
    mut optimizer: Option<&mut Sgd>,
) -> ExampleResult<Metrics> {
    model.train(optimizer.is_some());
    let mut metrics = Metrics::default();
    for (index, batch) in loader.iter().enumerate() {
        let ImageBatch { images, labels, .. } = batch?;
        let images = images.to_device(device)?;
        let device_labels = labels.to_device(device)?;
        let key = key.fold_in(index as u64);
        let forward = || {
            let logits = model.forward(&images, key)?;
            let loss = cross_entropy(&logits, &device_labels, Reduction::Mean)?;
            Ok::<_, rivet_core::Error>((logits, loss))
        };
        if let Some(optimizer) = optimizer.as_deref_mut() {
            optimizer.zero_grad(model)?;
            let (logits, loss) = forward()?;
            metrics.record(&logits, &labels, &loss)?;
            loss.backward()?;
            optimizer.step(model)?;
        } else {
            let (logits, loss) = no_grad(forward)?;
            metrics.record(&logits, &labels, &loss)?;
        }
    }
    if metrics.samples == 0 {
        return Err(io::Error::other("data loader did not yield a batch").into());
    }
    Ok(metrics)
}

fn main() -> ExampleResult<()> {
    let args = Args::parse();
    if args.batch_size < 2 || args.max_train_batches == Some(0) || args.max_test_batches == Some(0)
    {
        return Err(io::Error::other(
            "batch size must be at least 2 and batch limits must be positive",
        )
        .into());
    }
    let device = args.device.parse::<Device>()?;
    let key = RandomKey::new(args.seed);
    let mut optimizer = Sgd::new(
        args.lr,
        SgdConfig {
            momentum: 0.9,
            weight_decay: 5e-4,
            ..Default::default()
        },
    )?;
    let mut scheduler = LrScheduler::new(
        &mut optimizer,
        Schedule::Step {
            step_size: args.lr_step_size,
            gamma: 0.1,
        },
    )?;
    let (train, test) = load_splits(args.offline)?;
    println!(
        "CIFAR-10: {} train images, {} test images; compute device {device}",
        train.len(),
        test.len()
    );
    let mut model = resnet18(10, DType::F32, &device, key.fold_in(0))?;
    for epoch in 0..args.epochs {
        let start = Instant::now();
        let epoch_key = key.fold_in(1).fold_in(epoch);
        let lr = optimizer.lr();
        let mut train_loader = data_loader(&train, &args, epoch, true)?;
        let train_metrics = run_split(
            &mut model,
            &mut train_loader,
            epoch_key.fold_in(0),
            &device,
            Some(&mut optimizer),
        )?;
        let mut test_loader = data_loader(&test, &args, epoch, false)?;
        let test_metrics = run_split(
            &mut model,
            &mut test_loader,
            epoch_key.fold_in(1),
            &device,
            None,
        )?;
        scheduler.step(&mut optimizer)?;

        println!(
            "epoch {}/{} lr={lr:.5} elapsed={:.2}s",
            epoch + 1,
            args.epochs,
            start.elapsed().as_secs_f64()
        );
        train_metrics.report("train");
        test_metrics.report("test");
    }
    if let Some(path) = &args.checkpoint {
        let state = model
            .state_dict()
            .into_iter()
            .map(|(name, tensor)| Ok((name, tensor.to_device(&Device::Cpu)?)))
            .collect::<rivet_core::Result<_>>()?;
        Tensor::write_safetensors(path, &state)?;
        println!("Saved {}", path.display());
    }
    Ok(())
}
