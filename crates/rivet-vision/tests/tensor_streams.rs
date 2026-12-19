//! A data context returns ordinary core generators for every consumer.

use rivet_core::{DType, Device, Generator, Result, Tensor};
use rivet_data::RandomContext;
use rivet_data::sampler::permute;

#[test]
fn tensor_random_stream_matches_data_sampler() -> Result<()> {
    for seed in [0, 42, u64::MAX] {
        let context = RandomContext::new(seed).with_epoch(3);
        let mut data = context.tensor_stream();
        let random = Tensor::rand(41, DType::F32, &Device::Cpu, &mut context.tensor_stream())?;
        assert_eq!(
            random.to_vec::<f32>()?,
            (0..41).map(|_| data.next_f32()).collect::<Vec<_>>()
        );
        let permutation = Tensor::randperm(113, &Device::Cpu, &mut context.sampler_stream())?;
        assert_eq!(
            permutation.to_vec::<i64>()?,
            permute(113, context.sampler_seed())
                .into_iter()
                .map(|x| x as i64)
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
fn tensor_and_transform_share_one_draw_sequence() -> rivet_vision::VisionResult<()> {
    use rivet_data::{OpKey, SampleKey};
    use rivet_vision::api::RandomHorizontalFlipConfig;
    use rivet_vision::{DecodedSample, ImageSample};
    let mut rng: Generator = RandomContext::new(42).stream(
        SampleKey::from_index(7),
        OpKey::from_parts("RandomHorizontalFlip", 0),
    );
    let mut reference = rng.clone();
    let image = Tensor::rand([1, 1, 3], DType::F32, &Device::Cpu, &mut rng)?;
    let expected = (0..3).map(|_| reference.next_f32()).collect::<Vec<_>>();
    assert_eq!(image.to_vec::<f32>()?, expected);
    let sample = ImageSample::Decoded(DecodedSample {
        image: Tensor::from_slice(&[1u8, 2, 3, 4, 5, 6], [1, 2, 3], &Device::Cpu)?,
        label: 7,
    });
    let flipped = RandomHorizontalFlipConfig::new(0.5)
        .apply(sample, &mut rng)?
        .into_decoded()?;
    let expected = if reference.gen_bool(0.5)? {
        [4, 5, 6, 1, 2, 3]
    } else {
        [1, 2, 3, 4, 5, 6]
    };
    assert_eq!(flipped.image.to_vec::<u8>()?, expected);
    assert_eq!(rng.state(), reference.state());
    Ok(())
}
