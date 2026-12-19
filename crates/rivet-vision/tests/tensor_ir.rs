use rivet_core::{Device, Result, Tensor, make_ir};
use rivet_vision::{
    sample::ImageAxisOrder::{Chw, Hwc},
    transforms::{FlipDirection, NormalizeConfig, tensor},
};

#[test]
fn image_transform_is_one_portable_program() -> Result<()> {
    let images = Tensor::from_vec((0..24u8).collect(), (2, 2, 2, 3), &Device::Cpu)?;
    let starts = Tensor::from_slice(&[0i32, 1, 1, 0], (2, 2), &Device::Cpu)?;
    let flags = Tensor::from_slice(&[0u8, 1], 2, &Device::Cpu)?;
    let cfg = NormalizeConfig::new(vec![0.5], vec![0.5]);
    let transform = |xs: &[Tensor]| {
        let crop = tensor::crop(&xs[0], &xs[1], [1, 1], 0, Hwc)?;
        let flipped = tensor::flip(&crop, FlipDirection::Horizontal, Some(&xs[2]), Hwc)?;
        let normalized = tensor::normalize(&flipped, &cfg, Hwc)?;
        tensor::layout(&normalized, Hwc, Chw)
    };
    let xs = [images, starts, flags];
    let program = make_ir(transform, &xs.each_ref().map(|x| x.spec().clone()))?;
    let hlo = program.stablehlo_ir()?;
    assert!(!hlo.contains("custom_call"));
    for op in [
        "gather",
        "reverse",
        "select",
        "convert",
        "multiply",
        "add",
        "transpose",
    ] {
        assert!(hlo.contains(&format!("stablehlo.{op}")), "{hlo}");
    }
    let y = transform(&xs)?;
    assert_eq!(y.dims(), [2, 3, 1, 1]);
    for (v, pixel) in y.to_vec::<f32>()?.into_iter().zip([3, 4, 5, 18, 19, 20]) {
        assert!((v - (pixel as f32 / 127.5 - 1.)).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn batch_convenience_and_explicit_maps_use_the_same_sample_program() -> Result<()> {
    use rivet_core::vmap;
    let images = Tensor::from_vec((0..144u8).collect(), (2, 3, 2, 4, 3), &Device::Cpu)?;
    let origins = Tensor::from_slice(
        &[0i32, 0, 1, 2, 0, 2, 1, 0, 0, 1, 1, 1],
        (2, 3, 2),
        &Device::Cpu,
    )?;
    let flags = Tensor::from_slice(&[0u8, 1, 0, 1, 0, 1], (2, 3), &Device::Cpu)?;
    let cfg = NormalizeConfig::new(vec![0.1, 0.2, 0.3], vec![0.5; 3]);
    let sample = |[x, origin, flag]: &[Tensor; 3]| {
        let x = tensor::crop(x, origin, [2, 3], 1, Hwc)?;
        let x = tensor::flip(&x, FlipDirection::Horizontal, Some(flag), Hwc)?;
        tensor::normalize(&tensor::to_tensor(&x, Hwc)?, &cfg, Chw)
    };
    let inputs = [images, origins, flags];
    let nested = |xs: &[Tensor; 3]| vmap(|group| vmap(sample, group), xs);
    let output = nested(&inputs)?;
    assert_eq!(output.dims(), [2, 3, 3, 2, 3]);
    assert_eq!(
        output.to_vec::<f32>()?,
        vmap(sample, &inputs)?.to_vec::<f32>()?
    );
    let program = make_ir(
        |xs| nested(&[xs[0].clone(), xs[1].clone(), xs[2].clone()]),
        &inputs.each_ref().map(|x| x.spec().clone()),
    )?;
    let hlo = program.stablehlo_ir()?;
    assert_eq!(hlo.matches("\"stablehlo.gather\"").count(), 1);
    assert!(!hlo.contains("custom_call"));
    Ok(())
}

#[test]
fn random_image_ir_matches_host_streams_and_pixels() -> rivet_vision::VisionResult<()> {
    use rivet_data::{OpKey, RandomContext, SampleKey};
    use rivet_vision::{
        DecodedSample, ImageSample,
        pipeline::op::SampleContext,
        transforms::{RandomCropConfig, RandomHorizontalFlipConfig},
    };
    let random = RandomContext::new(u64::MAX).with_epoch(3);
    let crop_key = OpKey::from_parts("RandomCrop", 1);
    let flip_key = OpKey::from_parts("RandomHorizontalFlip", 0);
    let ids = [7i64, 0, 7, -1];
    let samples = Tensor::from_slice(&ids, ids.len(), &Device::Cpu)?;
    let data = (0..60u8).collect::<Vec<_>>();
    let x = Tensor::from_vec(data.repeat(ids.len()), (ids.len(), 4, 5, 3), &Device::Cpu)?;
    for (h, w, pad) in [(3, 4, 1), (2, 4, 2), (4, 5, 0)] {
        let augment = |xs: &[Tensor]| {
            let crop = SampleContext::batch_states(random, &xs[1], crop_key)?;
            let flip = SampleContext::batch_states(random, &xs[1], flip_key)?;
            let (image, crop_next) = tensor::random_crop(&xs[0], &crop, [h, w], pad, Hwc)?;
            let (image, flip_next) = tensor::random_horizontal_flip(&image, &flip, 0.5, Hwc)?;
            Ok([image, crop_next, flip_next])
        };
        let ir = make_ir(augment, &[x.spec().clone(), samples.spec().clone()])?;
        let hlo = ir.stablehlo_ir()?;
        assert!(!hlo.contains("custom_call"));
        for op in [
            "stablehlo.xor",
            "stablehlo.gather",
            "stablehlo.reverse",
            "stablehlo.select",
        ] {
            assert!(hlo.contains(op), "missing {op}");
        }
        let [out, crops, flips] = augment(&[x.clone(), samples.clone()])?;
        let mut expected = Vec::new();
        let mut crop_states = Vec::new();
        let mut flip_states = Vec::new();
        for id in ids {
            let ctx = SampleContext {
                random,
                sample_key: SampleKey::from_u64(id as u64),
            };
            let mut crop = ctx.stream(crop_key);
            let mut flip = ctx.stream(flip_key);
            let sample = ImageSample::Decoded(DecodedSample {
                image: Tensor::from_slice(&data, (4, 5, 3), &Device::Host)?,
                label: 0,
            });
            let sample = RandomCropConfig::new(w as u32, h as u32, pad as u32)
                .apply(sample, &mut crop, Hwc)?;
            let image = RandomHorizontalFlipConfig::new(0.5)
                .apply(sample, &mut flip)?
                .into_decoded()?
                .image;
            expected.extend(image.to_vec::<u8>()?);
            crop_states.push(crop.state() as i64);
            flip_states.push(flip.state() as i64);
        }
        assert_eq!(out.to_vec::<u8>()?, expected);
        assert_eq!(crops.to_vec::<i64>()?, crop_states);
        assert_eq!(flips.to_vec::<i64>()?, flip_states);
    }
    Ok(())
}
