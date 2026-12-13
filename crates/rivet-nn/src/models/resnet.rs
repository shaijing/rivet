use crate::{
    Activation, AdaptiveAvgPool2d, BatchNorm2d, Conv2d, ConvOptions, Flatten, Linear, MaxPool2d,
    Pool2dOptions, Residual, Sequential, SpatialLayout, invalid,
};
use rivet_core::{DType, Device, RandomKey, Result};

const LAYOUT: SpatialLayout = SpatialLayout::ChannelsFirst;

struct Builder<'a> {
    dtype: DType,
    device: &'a Device,
}

impl Builder<'_> {
    fn conv(
        &self,
        input_channels: usize,
        output_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        key: RandomKey,
    ) -> Result<Conv2d> {
        Conv2d::new(
            input_channels,
            output_channels,
            [kernel; 2],
            ConvOptions {
                stride: [stride; 2],
                padding: [padding; 2],
                ..Default::default()
            },
            false,
            self.dtype,
            self.device,
            key,
        )
    }

    fn norm(&self, channels: usize) -> Result<BatchNorm2d> {
        BatchNorm2d::new(channels, 1e-5, 0.1, true, LAYOUT, self.dtype, self.device)
    }

    fn basic_block(
        &self,
        input_channels: usize,
        output_channels: usize,
        stride: usize,
        key: RandomKey,
    ) -> Result<Sequential> {
        let mut branch = Sequential::new();
        branch.add(
            "conv1",
            self.conv(
                input_channels,
                output_channels,
                3,
                stride,
                1,
                key.fold_in(0),
            )?,
        )?;
        branch.add("bn1", self.norm(output_channels)?)?;
        branch.add_activation("relu", Activation::Relu)?;
        branch.add(
            "conv2",
            self.conv(output_channels, output_channels, 3, 1, 1, key.fold_in(1))?,
        )?;
        branch.add("bn2", self.norm(output_channels)?)?;

        let shortcut = if stride != 1 || input_channels != output_channels {
            let mut projection = Sequential::new();
            projection.add(
                "conv",
                self.conv(
                    input_channels,
                    output_channels,
                    1,
                    stride,
                    0,
                    key.fold_in(2),
                )?,
            )?;
            projection.add("bn", self.norm(output_channels)?)?;
            Some(projection)
        } else {
            None
        };

        let mut block = Sequential::new();
        block.add("residual", Residual::new(branch, shortcut)?)?;
        block.add_activation("relu", Activation::Relu)?;
        Ok(block)
    }
}

/// Construct a ResNet-18 classifier for NCHW RGB images.
///
/// The model starts in training mode with randomly initialized weights.
pub fn resnet18(
    classes: usize,
    dtype: DType,
    device: &Device,
    key: RandomKey,
) -> Result<Sequential> {
    if classes == 0 {
        return Err(invalid("resnet18", "class count must be positive"));
    }
    if !matches!(dtype, DType::F32 | DType::F64) {
        return Err(invalid("resnet18", "dtype must be float32 or float64"));
    }
    let builder = Builder { dtype, device };
    let mut model = Sequential::new();
    model.add("conv1", builder.conv(3, 64, 7, 2, 3, key.fold_in(0))?)?;
    model.add("bn1", builder.norm(64)?)?;
    model.add_activation("relu", Activation::Relu)?;
    model.add(
        "maxpool",
        MaxPool2d::new(Pool2dOptions {
            kernel_size: [3; 2],
            stride: [2; 2],
            padding: [1; 2],
            layout: LAYOUT,
        })?,
    )?;

    let mut input_channels = 64;
    for (stage, channels) in [64, 128, 256, 512].into_iter().enumerate() {
        let stage_key = key.fold_in(stage as u64 + 1);
        let mut blocks = Sequential::new();
        let stride = if stage == 0 { 1 } else { 2 };
        blocks.add(
            "0",
            builder.basic_block(input_channels, channels, stride, stage_key.fold_in(0))?,
        )?;
        blocks.add(
            "1",
            builder.basic_block(channels, channels, 1, stage_key.fold_in(1))?,
        )?;
        model.add(format!("layer{}", stage + 1), blocks)?;
        input_channels = channels;
    }

    model.add("avgpool", AdaptiveAvgPool2d::new([1, 1], LAYOUT)?)?;
    model.add("flatten", Flatten::default())?;
    model.add(
        "fc",
        Linear::new(512, classes, true, dtype, device, key.fold_in(5))?,
    )?;
    Ok(model)
}
