use rivet_core::{DType, Device, RandomKey, Result, Tensor};
use rivet_nn::{Conv3d, ConvOptions, ConvTranspose3d, Module};

#[test]
fn volume_convolution_depth_stride_dilation_and_adjoint() -> Result<()> {
    let device = &Device::Cpu;
    let key = RandomKey::new(11);
    let forward_options = ConvOptions {
        padding: [1, 0, 0],
        stride: [2, 1, 1],
        dilation: [2, 1, 1],
        ..Default::default()
    };
    let mut conv = Conv3d::new(
        1,
        1,
        [2, 1, 1],
        forward_options,
        false,
        DType::F64,
        device,
        key,
    )?;
    let mut transpose = ConvTranspose3d::new(
        1,
        1,
        [2, 1, 1],
        ConvOptions {
            output_padding: [1, 0, 0],
            ..forward_options
        },
        false,
        DType::F64,
        device,
        key,
    )?;
    let weight = Tensor::from_slice(&[2.0f64, 3.0], [1, 1, 2, 1, 1], device)?.require_grad()?;
    conv.weight = weight.clone();
    transpose.weight = weight;
    let input = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], [1, 1, 6, 1, 1], device)?
        .require_grad()?;
    let seed = Tensor::from_slice(&[1.0f64, 2.0, 3.0], [1, 1, 3, 1, 1], device)?;
    let y = conv.forward(&input)?;
    assert_eq!(y.detach().to_vec::<f64>()?, [6.0, 16.0, 26.0]);
    y.backward_with(&seed)?;
    let dx = transpose.forward(&seed)?;
    assert_eq!(
        dx.detach().to_vec::<f64>()?,
        [0.0, 7.0, 0.0, 12.0, 0.0, 9.0]
    );
    assert_eq!(
        input.grad()?.expect("input gradient").to_vec::<f64>()?,
        dx.detach().to_vec::<f64>()?,
    );
    assert_eq!(
        conv.weight
            .grad()?
            .expect("weight gradient")
            .to_vec::<f64>()?,
        [16.0, 28.0]
    );
    Ok(())
}
