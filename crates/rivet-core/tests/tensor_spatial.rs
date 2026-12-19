use rivet_core::{
    ConvOptions, Device, GridPadding, GridSampleOptions, Pool2dOptions, ResizeMode, ResizeOptions,
    Result,
    SpatialLayout::{ChannelsFirst, ChannelsLast},
    Tensor,
};

const CPU: Device = Device::Cpu;

#[test]
fn pooling_respects_layout_padding_and_partial_windows() -> Result<()> {
    let x = Tensor::arange(0f32, 13., &CPU)?
        .narrow(0, 1, 12)?
        .reshape([2, 2, 3])?;
    let opts = Pool2dOptions::new([2, 2]);
    assert_eq!(x.avg_pool2d(opts, true)?.to_vec::<f32>()?, [3., 9.]);
    let y = x.permute(&[1, 2, 0])?;
    let padded = Pool2dOptions {
        padding: [1, 1],
        layout: ChannelsLast,
        ..opts
    };
    assert_eq!(
        y.max_pool2d(padded)?.to_vec::<f32>()?,
        [1., 7., 3., 9., 4., 10., 6., 12.]
    );
    assert_eq!(
        y.avg_pool2d(padded, false)?.to_vec::<f32>()?,
        [1., 7., 2.5, 8.5, 4., 10., 5.5, 11.5]
    );
    assert_eq!(y.avg_pool2d(padded, true)?.to_vec::<f32>()?[0], 0.25);
    assert_eq!(
        y.adaptive_avg_pool2d([1, 2], ChannelsLast)?
            .to_vec::<f32>()?,
        [3., 9., 4., 10.]
    );
    assert_eq!(
        x.adaptive_max_pool2d([1, 2], ChannelsFirst)?
            .to_vec::<f32>()?,
        [5., 6., 11., 12.]
    );
    let nan = Tensor::from_vec(vec![f32::NAN, 1., 2., 3.], [1, 2, 2], &CPU)?;
    assert!(nan.max_pool2d(opts)?.to_vec::<f32>()?[0].is_nan());
    Ok(())
}

#[test]
fn interpolation_modes_and_grid_coordinates() -> Result<()> {
    let seq = Tensor::from_vec(vec![1i64, 2, 3], [1, 3], &CPU)?;
    assert_eq!(
        seq.upsample_nearest1d(2, ChannelsFirst)?.to_vec::<i64>()?,
        [1, 2]
    );
    assert_eq!(
        seq.interpolate1d(
            2,
            ResizeOptions {
                mode: ResizeMode::NearestExact,
                ..Default::default()
            }
        )?
        .to_vec::<i64>()?,
        [1, 3]
    );
    let x = Tensor::arange(1f64, 5., &CPU)?.reshape([1, 2, 2])?;
    assert_eq!(
        x.upsample_bilinear2d([3, 3], true, ChannelsFirst)?
            .to_vec::<f64>()?,
        [1., 1.5, 2., 2., 2.5, 3., 3., 3.5, 4.]
    );
    let grid = Tensor::from_vec(vec![-1f64, -1., 0., 0., 1., 1., 3., 3.], [1, 4, 2], &CPU)?;
    assert_eq!(
        x.grid_sample_2d(&grid, Default::default())?
            .to_vec::<f64>()?,
        [0.25, 2.5, 1., 0.]
    );
    let opts = GridSampleOptions {
        mode: ResizeMode::Nearest,
        padding: GridPadding::Reflection,
        align_corners: true,
        ..Default::default()
    };
    assert_eq!(
        x.grid_sample_2d(&grid, opts)?.to_vec::<f64>()?,
        [1., 1., 4., 1.]
    );
    Ok(())
}

#[test]
fn convolution_groups_dilation_and_output_padding() -> Result<()> {
    let x = Tensor::arange(1f32, 9., &CPU)?.reshape([2, 4])?;
    let w = Tensor::from_vec(vec![1f32, 2., 3., 4.], [2, 1, 2], &CPU)?;
    let bias = Tensor::from_vec(vec![1f32, 2.], [2], &CPU)?;
    let opts = ConvOptions {
        groups: 2,
        dilation: [2],
        ..Default::default()
    };
    assert_eq!(
        x.conv1d(&w, Some(&bias), opts)?.to_vec::<f32>()?,
        [8., 11., 45., 52.]
    );
    let opts = ConvOptions {
        groups: 2,
        stride: [2],
        output_padding: [1],
        layout: ChannelsLast,
        ..Default::default()
    };
    let y = x.transpose(0, 1)?.conv_transpose1d(&w, None, opts)?;
    assert_eq!(y.dims(), [9, 2]);
    assert_eq!(
        y.to_vec::<f32>()?,
        [
            1., 15., 2., 20., 2., 18., 4., 24., 3., 21., 6., 28., 4., 24., 8., 32., 0., 0.
        ]
    );
    Ok(())
}

#[test]
fn folding_sums_overlaps_and_zero_fills_gaps() -> Result<()> {
    let x = Tensor::arange(1i32, 7, &CPU)?;
    let windows = x.unfold(0, 3, 1)?;
    assert!(windows.same_storage(&x));
    assert_eq!(
        windows.fold(0, 6, 1)?.to_vec::<i32>()?,
        [1, 4, 9, 12, 10, 6]
    );
    assert_eq!(
        x.unfold(0, 2, 3)?.fold(0, 6, 3)?.to_vec::<i32>()?,
        [1, 2, 0, 4, 5, 0]
    );
    let columns = Tensor::from_vec(vec![1i32; 16], [4, 4], &CPU)?;
    assert_eq!(
        columns
            .fold2d([3, 3], [2, 2], Default::default())?
            .to_vec::<i32>()?,
        [1, 2, 1, 2, 4, 2, 1, 2, 1]
    );
    Ok(())
}

#[test]
fn invalid_geometry_is_rejected_and_empty_batches_are_preserved() -> Result<()> {
    let x = Tensor::arange(1f32, 5., &CPU)?.reshape([1, 1, 2, 2])?;
    let opts = Pool2dOptions::new([0, 1]);
    assert!(x.avg_pool2d(opts, true).is_err());
    assert!(
        x.max_pool2d(Pool2dOptions {
            padding: [2, 0],
            ..Pool2dOptions::new([2, 2])
        })
        .is_err()
    );
    assert!(x.adaptive_avg_pool2d([2, 0], ChannelsFirst).is_err());
    assert!(
        x.interpolate2d(
            [2, 2],
            ResizeOptions {
                antialias: true,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        x.conv2d(
            &x,
            None,
            ConvOptions {
                padding: [usize::MAX, 0],
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        x.conv_transpose2d(
            &x,
            None,
            ConvOptions {
                output_padding: [0, 1],
                ..Default::default()
            }
        )
        .is_err()
    );
    let empty = x.narrow(0, 0, 0)?;
    assert_eq!(
        empty.conv2d(&x, None, Default::default())?.dims(),
        [0, 1, 1, 1]
    );
    assert_eq!(
        empty.upsample_nearest2d([3, 4], ChannelsFirst)?.dims(),
        [0, 1, 3, 4]
    );
    Ok(())
}
