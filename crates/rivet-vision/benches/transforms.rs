use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use rivet_core::{DType, Device, Generator, Tensor};
use rivet_data::{OpKey, RandomContext, SampleKey};
use rivet_vision::api::*;

fn sample(input: &Tensor) -> ImageSample {
    ImageSample::Decoded(DecodedSample {
        image: input.clone(),
        label: 0,
    })
}

fn resize_vertical(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("resize_vertical");
    for (width, height, output_height) in [(31usize, 33, 57), (223, 447, 225), (641, 481, 239)] {
        let input = Tensor::from_exact_iter(
            (0..width * height * 3).map(|i| (i.wrapping_mul(17) ^ (i / 31)) as u8),
            [height, width, 3],
            &Device::Cpu,
        )
        .unwrap();
        group.throughput(Throughput::Elements((width * output_height) as u64));
        for mode in [
            InterpolationMode::Bilinear,
            InterpolationMode::Bicubic,
            InterpolationMode::Lanczos3,
        ] {
            let resize = ResizeConfig::with_interpolation(width as u32, output_height as u32, mode);
            let name = format!("{mode:?}/{width}x{height}-to-{output_height}");
            group.bench_function(BenchmarkId::from_parameter(name), |bench| {
                bench.iter(|| black_box(resize.apply(black_box(sample(&input))).unwrap()));
            });
        }
    }
    group.finish();
}

fn box_blur(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("box_blur");
    for (size, kernel) in [
        (32usize, 3),
        (32, 31),
        (224, 3),
        (224, 9),
        (224, 31),
        (512, 9),
    ] {
        let u8_input = Tensor::from_exact_iter(
            (0..size * size * 3).map(|i| (i.wrapping_mul(17) ^ (i / 31)) as u8),
            [size, size, 3],
            &Device::Cpu,
        )
        .unwrap();
        let config = V2Config::Blur {
            kernel_range: (kernel, kernel),
        };
        let mut rng = Generator::new(42);
        group.throughput(Throughput::Elements((size * size) as u64));
        for input in [u8_input.clone(), u8_input.to_dtype(DType::F32).unwrap()] {
            let name = format!("{}/{size}x{size}/k{kernel}", input.dtype().name());
            group.bench_function(BenchmarkId::from_parameter(name), |bench| {
                bench.iter(|| {
                    black_box(
                        config
                            .apply(black_box(sample(&input)), ImageAxisOrder::Hwc, &mut rng)
                            .unwrap(),
                    )
                });
            });
        }
    }
    group.finish();
}

fn square_convolution(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("square_convolution");
    for (height, width, kernel) in [
        (32usize, 33, 3),
        (224, 225, 7),
        (224, 225, 19),
        (512, 513, 7),
    ] {
        let pixels = Tensor::from_exact_iter(
            (0..height * width * 3).map(|i| (i.wrapping_mul(17) ^ (i / 31)) as u8),
            [height, width, 3],
            &Device::Cpu,
        )
        .unwrap();
        group.throughput(Throughput::Elements((height * width) as u64));
        for (per_channel, padding_mode) in
            [(false, PaddingMode::Reflect), (true, PaddingMode::Constant)]
        {
            let config = V2Config::StochasticConvolution {
                kernel_range: (kernel, kernel),
                strength_range: (0.3, 0.3),
                per_channel,
                padding_mode,
            };
            let label = if per_channel { "channel" } else { "shared" };
            for input in [pixels.clone(), pixels.to_dtype(DType::F32).unwrap()] {
                let name = format!(
                    "{label}/{}/{height}x{width}/k{kernel}",
                    input.dtype().name()
                );
                let mut rng = Generator::new(42);
                group.bench_function(BenchmarkId::from_parameter(name), |bench| {
                    bench.iter(|| {
                        black_box(
                            config
                                .apply(black_box(sample(&input)), ImageAxisOrder::Hwc, &mut rng)
                                .unwrap(),
                        )
                    });
                });
            }
        }
    }
    group.finish();
}

fn transforms(criterion: &mut Criterion) {
    for size in [32usize, 224, 512] {
        // Benchmark the nonzero offsets used by the decoded slab cache.
        let input = Tensor::from_vec(
            (0..2 * size * size * 3)
                .map(|i| ((i * 17 + i / 31) % 256) as u8)
                .collect::<Vec<_>>(),
            [2, size, size, 3],
            &Device::Cpu,
        )
        .unwrap()
        .get(1)
        .unwrap();
        let mut group = criterion.benchmark_group(format!("transforms/{size}"));
        group.throughput(Throughput::Elements(1));
        macro_rules! run {
            ($name:expr, $body:expr) => {
                group.bench_function(BenchmarkId::from_parameter($name), |b| {
                    b.iter(|| black_box($body))
                });
            };
        }
        run!(
            "gaussian_blur_k7",
            GaussianBlurConfig::new(1.0)
                .apply(black_box(sample(&input)))
                .unwrap()
        );
        run!(
            "brightness",
            BrightnessConfig::new(1.3)
                .apply(black_box(sample(&input)))
                .unwrap()
        );
        run!(
            "contrast",
            ContrastConfig::new(1.3)
                .apply(black_box(sample(&input)))
                .unwrap()
        );
        run!(
            "posterize",
            PosterizeConfig::new(4)
                .apply(black_box(sample(&input)), ImageAxisOrder::Hwc)
                .unwrap()
        );
        run!(
            "autocontrast",
            AutocontrastConfig::new()
                .apply(black_box(sample(&input)), ImageAxisOrder::Hwc)
                .unwrap()
        );
        run!(
            "equalize",
            EqualizeConfig::new()
                .apply(black_box(sample(&input)), ImageAxisOrder::Hwc)
                .unwrap()
        );
        run!(
            "sharpness",
            SharpnessConfig::new(1.5)
                .apply(black_box(sample(&input)), ImageAxisOrder::Hwc)
                .unwrap()
        );
        run!(
            "convert_f32",
            ConvertImageDtypeConfig::new(DType::F32)
                .apply(black_box(sample(&input)), ImageAxisOrder::Hwc)
                .unwrap()
        );
        run!(
            "flip",
            FlipConfig::horizontal()
                .apply(black_box(sample(&input)))
                .unwrap()
        );
        run!(
            "pad4",
            PadConfig::new(4)
                .apply(black_box(sample(&input)), ImageAxisOrder::Hwc)
                .unwrap()
        );
        run!(
            "resize_half",
            ResizeConfig::new(size as u32 / 2, size as u32 / 2)
                .apply(black_box(sample(&input)))
                .unwrap()
        );
        let mut rng = RandomContext::new(42)
            .stream(SampleKey::from_index(0), OpKey::from_parts("RandomCrop", 0));
        run!(
            "random_crop_pad4",
            RandomCropConfig::new(size as u32, size as u32, 4)
                .apply(black_box(sample(&input)), &mut rng, ImageAxisOrder::Hwc)
                .unwrap()
        );
        group.finish();
    }
}
criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20).warm_up_time(Duration::from_millis(300)).measurement_time(Duration::from_secs(1));
    targets = transforms, resize_vertical, box_blur, square_convolution
}
criterion_main!(benches);
