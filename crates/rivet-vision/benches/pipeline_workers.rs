use std::hint::black_box;
use std::io::Cursor;
use std::sync::Arc;
use std::time::Duration;

use arrow_buffer::Buffer;
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb};

use rivet_core::{Device, Tensor};
use rivet_data::dataset::MemoryDataset;
use rivet_vision::batch::BatchMixConfig;
use rivet_vision::transforms::{RandAugmentConfig, RandomSnowConfig, SnowMethod};
use rivet_vision::{
    DenseImageMemoryDataset, EncodedImageSample, ImagePipeline, ImageSource, TransformSequence,
};

const SAMPLES: usize = 1024;
const BATCH: usize = 128;
const CLASSES: usize = 10;
const WORKERS: [usize; 6] = [0, 1, 2, 4, 8, 16];
const PREFETCH: usize = 2;
const SEED: u64 = 42;

fn decoded_source(size: usize) -> ImagePipeline {
    let pixels = Tensor::from_exact_iter(
        (0..SAMPLES * size * size * 3).map(|i| i.wrapping_mul(17).wrapping_add(i / 31) as u8),
        [SAMPLES, size, size, 3],
        &Device::Cpu,
    )
    .unwrap();
    let labels = Tensor::from_exact_iter(
        (0..SAMPLES).map(|index| (index % CLASSES) as i64),
        [SAMPLES],
        &Device::Cpu,
    )
    .unwrap();
    let dataset = Arc::new(DenseImageMemoryDataset::new(pixels, labels).unwrap());
    ImagePipeline::from_source(ImageSource::from_dense_decoded(dataset))
}

fn encoded_source(format: ImageFormat) -> ImagePipeline {
    let image = ImageBuffer::from_fn(96, 96, |x, y| {
        Rgb([(x + y) as u8, (2 * x + y) as u8, (x + 3 * y) as u8])
    });
    let mut bytes = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut bytes, format)
        .unwrap();
    let bytes = Buffer::from(bytes.into_inner());
    let samples = (0..SAMPLES)
        .map(|index| EncodedImageSample {
            image: bytes.clone(),
            label: index as i64,
        })
        .collect();
    ImagePipeline::new(Arc::new(MemoryDataset::new(samples)))
}

fn normalize(pipeline: ImagePipeline) -> ImagePipeline {
    pipeline.normalize(vec![0.4914, 0.4822, 0.4465], vec![0.2470, 0.2435, 0.2616])
}

fn pipeline_workers(criterion: &mut Criterion) {
    let small = decoded_source(32);
    let cifar = small
        .clone()
        .random_crop(32, 32, 4)
        .random_horizontal_flip(0.5);
    let decoded = decoded_source(96);
    let snow = |method| {
        normalize(decoded.clone().random_snow(RandomSnowConfig {
            snow_point_range: (0.1, 0.3),
            brightness_coeff: 2.0,
            method,
        }))
        .hwc_to_chw()
    };
    let workloads = [
        (
            "crop_flip_normalize_chw",
            normalize(cifar.clone()).hwc_to_chw(),
        ),
        (
            "crop_flip_to_tensor_normalize",
            normalize(cifar.clone().to_tensor()),
        ),
        (
            "resized_crop_jitter_normalize",
            normalize(
                decoded
                    .clone()
                    .random_resized_crop(64, 64)
                    .random_horizontal_flip(0.5)
                    .color_jitter(0.125, 0.4, 0.033),
            )
            .hwc_to_chw(),
        ),
        (
            "affine_blur",
            decoded.clone().random_affine(15.0).gaussian_blur(1.2),
        ),
        ("snow_bleach_normalize", snow(SnowMethod::Bleach)),
        ("snow_texture_normalize", snow(SnowMethod::Texture)),
        (
            "five_crop_normalize",
            normalize(decoded.clone().five_crop(64, 64)).hwc_to_chw(),
        ),
        (
            "png_decode_resize_normalize",
            normalize(
                encoded_source(ImageFormat::Png)
                    .decode_image()
                    .resize(64, 64),
            )
            .hwc_to_chw(),
        ),
        ("normalize_chw", normalize(small).hwc_to_chw()),
        (
            "jpeg_decode_crop_normalize",
            normalize(
                encoded_source(ImageFormat::Jpeg)
                    .decode_image()
                    .random_crop(64, 64, 4),
            )
            .hwc_to_chw(),
        ),
        (
            "center_crop_grayscale_normalize",
            decoded
                .clone()
                .center_crop(64, 64)
                .grayscale(1)
                .normalize(vec![0.5], vec![0.25])
                .hwc_to_chw(),
        ),
        (
            "rand_augment_erasing_normalize",
            normalize(
                cifar
                    .clone()
                    .rand_augment(RandAugmentConfig::default())
                    .random_erasing(0.25),
            )
            .hwc_to_chw(),
        ),
        (
            "random_choice_normalize",
            normalize(decoded.clone().random_choice(vec![
                TransformSequence::new().random_apply(
                    0.5,
                    TransformSequence::new().color_jitter(0.125, 0.4, 0.033),
                ),
                TransformSequence::new().posterize(5).autocontrast(),
            ]))
            .hwc_to_chw(),
        ),
        (
            "perspective_noise_normalize",
            normalize(
                decoded
                    .random_perspective(0.4, 0.5)
                    .gaussian_noise(0.0, 0.04, true),
            )
            .hwc_to_chw(),
        ),
    ];

    let batch_pipeline = normalize(cifar).hwc_to_chw().batch(BATCH, false);
    let mixed = [("crop_flip_mixup", false), ("crop_flip_cutmix", true)].map(|(name, cutmix)| {
        (
            name,
            batch_pipeline.clone().batch_mix(BatchMixConfig {
                cutmix,
                alpha: 0.8,
                num_classes: Some(CLASSES),
            }),
            true,
        )
    });

    let mut group = criterion.benchmark_group("pipeline_workers");
    group.throughput(Throughput::Elements((SAMPLES - BATCH) as u64));
    let workloads = workloads
        .into_iter()
        .map(|(name, pipeline)| (name, pipeline.batch(BATCH, false), false))
        .chain(mixed);
    for (name, pipeline, soft_labels) in workloads {
        for workers in WORKERS {
            let pipeline = pipeline
                .clone()
                .seed(SEED)
                .workers(workers)
                .prefetch_batches(PREFETCH);
            group.bench_function(BenchmarkId::new(name, format!("workers={workers}")), |b| {
                // Per-iteration setup lets us isolate steady execution while
                // keeping at most one live worker pool per benchmark.
                b.iter_batched_ref(
                    || {
                        let mut loader = pipeline.clone().compile().unwrap();
                        let first = loader.next_batch().unwrap().unwrap();
                        assert_eq!(first.images.dims()[0], BATCH * loader.info.views_per_sample);
                        if soft_labels {
                            assert_eq!(first.labels.dims(), [BATCH, CLASSES]);
                        }
                        black_box(first);
                        loader
                    },
                    |loader| {
                        let mut rows = 0;
                        while let Some(batch) = loader.next_batch().unwrap() {
                            rows += batch.images.dims()[0];
                            black_box(batch);
                        }
                        assert_eq!(rows, (SAMPLES - BATCH) * loader.info.views_per_sample);
                    },
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    targets = pipeline_workers
}
criterion_main!(benches);
