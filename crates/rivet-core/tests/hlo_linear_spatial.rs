use rivet_core::{
    DType, Device, LoweringContext, LoweringTarget, ResizeMode, ResizeOptions, Result,
    SpatialLayout, Tensor, TensorSpec, make_ir,
};

#[test]
fn pivoted_elimination_is_a_loop_on_all_targets() -> Result<()> {
    let spec = TensorSpec::new(&[32, 32], DType::F64, Device::Cpu);
    let p = make_ir(
        |xs| {
            let a = &xs[0];
            Ok((a.solve(a)?, a.inv()?, a.det()?))
        },
        &[spec],
    )?;
    for target in [
        LoweringTarget::Cpu,
        LoweringTarget::Cuda,
        LoweringTarget::Portable,
    ] {
        let text = p.stablehlo_ir_with(LoweringContext { target })?;
        assert!(!text.contains("custom_call"));
        assert_eq!(text.matches("stablehlo.while").count(), 3);
        assert_eq!(text.matches("stablehlo.triangular_solve").count(), 2);
    }
    Ok(())
}

#[test]
fn contractions_and_sampling_have_portable_graphs() -> Result<()> {
    let spec = TensorSpec::new(&[2, 3, 4], DType::F64, Device::Cpu);
    let p = make_ir(
        |xs| {
            let x = &xs[0];
            let y = x.interpolate2d(
                [2, 2],
                ResizeOptions {
                    mode: ResizeMode::Linear,
                    antialias: true,
                    ..Default::default()
                },
            )?;
            let m = x.adaptive_max_pool2d([2, 3], SpatialLayout::ChannelsFirst)?;
            let q = Tensor::einsum("ijk,ilk->ijl", &[x, x])?;
            Ok(vec![x.cov(2, 1)?, q, y, m])
        },
        &[spec],
    )?;
    let text = p.stablehlo_ir()?;
    assert!(!text.contains("custom_call"));
    assert!(text.contains("stablehlo.dot_general"));
    assert!(text.contains("stablehlo.gather"));
    Ok(())
}

#[test]
fn padded_fold_drops_outside_updates_and_preserves_channel_order() -> Result<()> {
    let col = Tensor::ones([2, 18, 4], DType::I32, &Device::Cpu)?;
    let folded = col.fold2d(
        [2, 2],
        [3, 3],
        rivet_core::ConvOptions {
            padding: [1, 1],
            layout: SpatialLayout::ChannelsLast,
            ..Default::default()
        },
    )?;
    assert_eq!(folded.dims(), [2, 2, 2, 2]);
    assert_eq!(folded.to_vec::<i32>()?, [4; 16]);
    Ok(())
}
