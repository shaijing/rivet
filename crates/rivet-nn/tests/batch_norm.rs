use rivet_core::{DType, Device, Result, Tensor};
use rivet_nn::{BatchNorm2d, SpatialLayout, StatefulModule};

#[test]
fn batch_norm_updates_sample_variance_and_freezes_it_in_eval() -> Result<()> {
    let mut layer = BatchNorm2d::new(
        1,
        0.0,
        0.5,
        true,
        SpatialLayout::ChannelsFirst,
        DType::F64,
        &Device::Cpu,
    )?;
    let input = Tensor::from_slice(&[1.0f64, 3.0, 5.0, 7.0], [2, 1, 1, 2], &Device::Cpu)?;
    let output = layer.forward(&input)?;
    let expected_scale = 5.0f64.sqrt().recip();
    let values = output.detach().flatten_all()?.to_vec1::<f64>()?;
    for (value, expected) in values.iter().zip([-3.0, -1.0, 1.0, 3.0]) {
        assert!((value - expected * expected_scale).abs() < 1e-12);
    }
    let buffers = layer.named_buffers();
    assert_eq!(buffers["running_mean"].to_vec1::<f64>()?, [2.0]);
    let running_variance = (1.0 + 20.0 / 3.0) * 0.5;
    assert!((buffers["running_var"].to_vec1::<f64>()?[0] - running_variance).abs() < 1e-12);

    layer.eval();
    let eval = layer
        .forward(&input)?
        .detach()
        .flatten_all()?
        .to_vec1::<f64>()?;
    assert!((eval[0] + running_variance.sqrt().recip()).abs() < 1e-12);
    assert_eq!(
        layer.named_buffers()["running_var"].to_vec1::<f64>()?,
        buffers["running_var"].to_vec1::<f64>()?
    );
    Ok(())
}
