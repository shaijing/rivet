#![cfg(feature = "autograd")]
use rivet_core::{
    ConvOptions, DType, Device, Pool2dOptions, Result, SpatialLayout, Tensor,
    autograd::{grad, grad_wrt, no_grad},
};
const CPU: Device = Device::Cpu;

#[test]
fn grouped_dilated_products_match_centered_differences() -> Result<()> {
    for transpose in [false, true] {
        let opts = ConvOptions {
            stride: [2],
            dilation: [2],
            padding: [1],
            output_padding: [usize::from(transpose)],
            groups: 2,
            layout: SpatialLayout::ChannelsLast,
        };
        let x = Tensor::arange(-5f64, 5., &CPU)?
            .reshape([2, 5])?
            .t()?
            .div_scalar(4f64)?;
        let w = Tensor::arange(-4f64, 4., &CPU)?
            .reshape(if transpose { [2, 2, 2] } else { [4, 1, 2] })?
            .div_scalar(3f64)?;
        let b = Tensor::from_slice(&[0.25f64, -1., 0., 0.5], 4, &CPU)?;
        let mut args = [x, w, b];
        let loss = |p: &[Tensor]| {
            let y = if transpose {
                p[0].conv_transpose1d(&p[1], Some(&p[2]), opts)?
            } else {
                p[0].conv1d(&p[1], Some(&p[2]), opts)?
            };
            y.square()?.sum_all()
        };
        let gradients = grad_wrt(loss, [0, 1, 2])?(&args)?;
        for (position, dx) in gradients.iter().enumerate() {
            let original = args[position].clone();
            let shape = original.shape();
            assert_eq!(shape, dx.shape());
            let mut data = original.to_vec::<f64>()?;
            for (j, analytic) in dx.to_vec::<f64>()?.iter().enumerate() {
                let old = data[j];
                let h = 1e-6;
                data[j] = old + h;
                args[position] = Tensor::from_slice(&data, shape, &CPU)?;
                let plus = loss(&args)?.to_scalar::<f64>()?;
                data[j] = old - h;
                args[position] = Tensor::from_slice(&data, shape, &CPU)?;
                let minus = loss(&args)?.to_scalar::<f64>()?;
                data[j] = old;
                assert!((analytic - (plus - minus) / (2. * h)).abs() < 1e-6);
            }
            args[position] = original;
        }
    }
    Ok(())
}

#[test]
fn conv2d_only_keeps_required_operands_and_covers_empty_batches() -> Result<()> {
    let options = ConvOptions::default();
    let x = Tensor::ones([1, 2, 3], DType::F32, &CPU)?;
    let w = Tensor::ones([2, 1, 2, 2], DType::F32, &CPU)?;
    let b = Tensor::zeros(2, DType::F32, &CPU)?.require_grad()?;
    let y = x.conv2d(&w, Some(&b), options)?;
    assert!(x.is_storage_unique() && w.is_storage_unique());
    y.sum_all()?.backward()?;
    assert_eq!(b.grad()?.unwrap().to_vec::<f32>()?, [2., 2.]);
    let input = x.require_grad()?;
    let product = input.conv2d(&w, None, options)?;
    assert!(!w.is_storage_unique());
    product.sum_all()?.backward()?;
    assert_eq!(
        input.grad()?.unwrap().to_vec::<f32>()?,
        [2., 4., 2., 2., 4., 2.]
    );
    drop(product);
    assert!(w.is_storage_unique());
    assert!(!no_grad(|| input.conv2d(&w, None, options))?.requires_grad());
    let empty = Tensor::ones([0, 1, 2, 3], DType::F32, &CPU)?.require_grad()?;
    let w = w.require_grad()?;
    b.zero_grad()?;
    empty.conv2d(&w, Some(&b), options)?.sum_all()?.backward()?;
    assert_eq!(empty.grad()?.unwrap().dims(), empty.dims());
    assert_eq!(w.grad()?.unwrap().to_vec::<f32>()?, [0.; 8]);
    assert_eq!(b.grad()?.unwrap().to_vec::<f32>()?, [0., 0.]);
    Ok(())
}

#[test]
fn transpose_output_padding_larger_than_stride_uses_original_extent() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], [1, 1, 2], &CPU)?.require_grad()?;
    let w = Tensor::from_slice(&[3f64, 5.], [1, 1, 1, 2], &CPU)?.require_grad()?;
    let bias = Tensor::zeros(1, DType::F64, &CPU)?.require_grad()?;
    let opts = ConvOptions {
        dilation: [1, 3],
        output_padding: [0, 2],
        ..Default::default()
    };
    let y = x.conv_transpose2d(&w, Some(&bias), opts)?;
    assert_eq!(y.dims(), [1, 1, 7]);
    let seed = Tensor::arange(1f64, 8., &CPU)?.reshape(y.shape())?;
    y.backward_with(&seed)?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, [23., 31.]);
    assert_eq!(w.grad()?.unwrap().to_vec::<f64>()?, [5., 14.]);
    assert_eq!(bias.grad()?.unwrap().to_vec::<f64>()?, [28.]);
    Ok(())
}

#[test]
fn pool_ties_nan_padding_and_overlap() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 1., 1., 1.], [1, 2, 2], &CPU)?;
    let mut opts = Pool2dOptions::new([2, 2]);
    opts.stride = [1, 1];
    let dx = grad(|t| t.max_pool2d(opts)?.sum_all())(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, [1., 0., 0., 0.]);
    let nan = Tensor::from_slice(&[f64::NAN, 0., f64::NAN, 2.], [1, 2, 2], &CPU)?;
    let dx = grad(|t| {
        t.adaptive_max_pool2d([1, 1], SpatialLayout::ChannelsFirst)?
            .sum_all()
    })(&nan)?;
    assert_eq!(dx.to_vec::<f64>()?, [0., 0., 1., 0.]);
    opts.padding = [1, 1];
    for (include, want) in [(true, 1.), (false, 2.25)] {
        let dx = grad(|t| t.avg_pool2d(opts, include)?.sum_all())(&x)?;
        assert_eq!(dx.to_vec::<f64>()?, [want; 4]);
    }
    let dx = grad(|t| {
        t.adaptive_avg_pool2d([3, 3], SpatialLayout::ChannelsFirst)?
            .sum_all()
    })(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, [2.25; 4]);
    Ok(())
}
