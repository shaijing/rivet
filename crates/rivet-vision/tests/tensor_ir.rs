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
