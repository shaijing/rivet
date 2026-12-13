use rivet_core::{DType, Device, RandomKey, Tensor};
use rivet_nn::{
    AdaptiveAvgPool2d, Conv2d, ConvOptions, MaxPool2d, Pool2dOptions, Sequential, SpatialLayout,
    StatefulModule,
};

#[test]
fn convolution_and_pooling_compose_with_state_and_backward()
-> Result<(), Box<dyn std::error::Error>> {
    let key = RandomKey::new(42);
    let conv = Conv2d::new(
        2,
        2,
        [1, 1],
        ConvOptions {
            groups: 2,
            ..Default::default()
        },
        false,
        DType::F32,
        &Device::Cpu,
        key,
    )?;
    let mut model = Sequential::new();
    model.add("conv", conv)?;
    model.add("max", MaxPool2d::new(Pool2dOptions::new([2, 2]))?)?;
    model.add(
        "avg",
        AdaptiveAvgPool2d::new([1, 1], SpatialLayout::ChannelsFirst)?,
    )?;

    let input = Tensor::ones([1, 2, 4, 4], DType::F32, &Device::Cpu)?;
    let mut state = model.state_dict();
    state.insert(
        "conv.weight".into(),
        Tensor::ones([2, 1, 1, 1], DType::F32, &Device::Cpu)?,
    );
    model.load_state_dict(&state, true)?;
    let output = model.forward(&input, key)?;
    assert_eq!(output.dims(), [1, 2, 1, 1]);
    assert_eq!(output.detach().sum_all()?.to_scalar::<f32>()?, 2.0);
    output.sum_all()?.backward()?;
    let gradient = model.named_parameters()["conv.weight"]
        .grad()?
        .expect("convolution weight gradient");
    assert_eq!(gradient.sum_all()?.to_scalar::<f32>()?, 2.0);
    Ok(())
}
