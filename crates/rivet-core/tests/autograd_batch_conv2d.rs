#![cfg(feature = "autograd")]
use rivet_core::{
    ConvOptions, DType, Device, Result, Shape, SpatialLayout, Tensor,
    autograd::{TensorSpec, grad_wrt, make_ir},
};

const CPU: Device = Device::Cpu;

fn sequence(shape: impl Into<Shape>) -> Result<Tensor> {
    let shape = shape.into();
    Tensor::arange(-4f64, shape.elem_count() as f64 - 4., &CPU)?.reshape(shape)
}

fn options() -> ConvOptions<2> {
    ConvOptions {
        stride: [2, 1],
        padding: [1, 1],
        dilation: [2, 1],
        groups: 2,
        ..Default::default()
    }
}

fn equal(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.dims(), b.dims());
    assert_eq!(a.to_vec::<f64>()?, b.to_vec::<f64>()?);
    Ok(())
}

#[test]
fn grouped_conv_is_a_composition_of_checked_transposable_actions() -> Result<()> {
    let opts = options();
    let args = [
        sequence([2, 4, 4, 5])?,
        sequence([6, 2, 2, 3])?,
        sequence(6)?,
    ];
    let lane = make_ir(
        |a| Ok(vec![a[0].conv2d(&a[1], Some(&a[2]), opts)?]),
        &args.each_ref().map(TensorSpec::of),
    )?;
    let reference = args[0].conv2d(&args[1], Some(&args[2]), opts)?;
    let (ys, linear) = lane.linearize()?.run(&args)?;
    equal(&ys[0], &reference)?;
    let dx = Tensor::ones_like(&args[0])?;
    let dw = Tensor::ones_like(&args[1])?;
    let db = Tensor::ones_like(&args[2])?;
    let dy = dx
        .conv2d(&args[1], Some(&db), opts)?
        .add(&args[0].conv2d(&dw, None, opts)?)?;
    equal(&linear.apply(&[dx, dw, db])?[0], &dy)?;
    let expected = grad_wrt(
        |p| p[0].conv2d(&p[1], Some(&p[2]), opts)?.sum_all(),
        [0, 1, 2],
    )?(&args)?;
    let actual = linear.transpose()?.apply(&[reference.ones_like()?])?;
    for (a, b) in actual.iter().zip(&expected) {
        equal(a, b)?;
    }
    Ok(())
}

#[test]
fn map_unbatched_channels_last_with_shared_or_mapped_filters() -> Result<()> {
    let opts = ConvOptions {
        layout: SpatialLayout::ChannelsLast,
        ..options()
    };
    let x = sequence([4, 5, 4])?;
    let w = sequence([6, 2, 2, 3])?;
    let lane = make_ir(
        |a| Ok(vec![a[0].conv2d(&a[1], None, opts)?]),
        &[TensorSpec::of(&x), TensorSpec::of(&w)],
    )?;
    for size in [0, 1, 3] {
        let input = sequence([4, size, 5, 4])?;
        for varied in [false, true] {
            let mapped = lane.vmap(size, &[Some(1), varied.then_some(-1)], &[Some(-1)])?;
            let weights = if varied {
                sequence([6, 2, 2, 3, size])?
            } else {
                w.clone()
            };
            let output = mapped.run(&[input.clone(), weights.clone()])?.remove(0);
            assert_eq!(output.dims(), [2, 5, 6, size]);
            for i in 0..size {
                let filter = if varied {
                    weights.get_on_dim(4, i)?
                } else {
                    weights.clone()
                };
                let expected = input.get_on_dim(1, i)?.conv2d(&filter, None, opts)?;
                equal(&output.get_on_dim(3, i)?, &expected)?;
            }
        }
    }
    Ok(())
}

#[test]
fn padding_skips_nonfinite_weights_and_preserves_mixed_derivatives() -> Result<()> {
    let x = Tensor::full(2f64, [1, 1, 1], &CPU)?;
    let w = Tensor::from_slice(&[f64::NAN, 3., f64::INFINITY], [1, 1, 1, 3], &CPU)?;
    let opts = ConvOptions {
        padding: [0, 1],
        ..Default::default()
    };
    let loss = make_ir(
        |p| Ok(vec![p[0].conv2d(&p[1], None, opts)?.sum_all()?]),
        &[TensorSpec::of(&x), TensorSpec::of(&w)],
    )?;
    let args = [x, w];
    assert_eq!(loss.run(&args)?[0].to_scalar::<f64>()?, 6.);
    let grad = loss.grad()?;
    let first = grad.run(&args)?;
    assert_eq!(first[0].to_vec::<f64>()?, [3.]);
    assert_eq!(first[1].to_vec::<f64>()?, [0., 2., 0.]);
    let mixed = make_ir(|a| Ok(vec![grad.replay(a)?[0].sum_all()?]), loss.inputs())?.grad()?;
    assert_eq!(mixed.run(&args)?[1].to_vec::<f64>()?, [0., 1., 0.]);
    Ok(())
}

#[test]
fn reject_invalid_geometry_even_with_an_empty_batch() -> Result<()> {
    let spec = |shape: [usize; 4]| TensorSpec::new(shape, DType::F32, CPU);
    let specs = [spec([0, 4, 4, 5])?, spec([6, 2, 2, 3])?];
    let trace = |opts| make_ir(|p| Ok(vec![p[0].conv2d(&p[1], None, opts)?]), &specs);
    assert_eq!(trace(options())?.output_specs(), [spec([0, 6, 2, 5])?]);
    for opts in [
        ConvOptions {
            groups: 0,
            ..options()
        },
        ConvOptions {
            groups: 1,
            ..options()
        },
        ConvOptions {
            stride: [1, 0],
            ..options()
        },
        ConvOptions {
            dilation: [0, 1],
            ..options()
        },
        ConvOptions {
            padding: [usize::MAX, 0],
            ..options()
        },
        ConvOptions {
            output_padding: [0, 1],
            ..options()
        },
    ] {
        assert!(trace(opts).is_err());
    }
    Ok(())
}

#[test]
#[cfg(target_pointer_width = "64")]
fn tracing_skips_large_all_padding_regions_without_materializing_them() -> Result<()> {
    let pad = 1usize << 30;
    let options = ConvOptions {
        padding: [0, pad],
        ..Default::default()
    };
    let image = TensorSpec::new([1, 1, 1], DType::F64, CPU)?;
    let filter = TensorSpec::new([1, 1, 1, 1], DType::F64, CPU)?;
    let p = make_ir(
        |a| Ok(vec![a[0].conv2d(&a[1], None, options)?]),
        &[image, filter],
    )?;
    assert_eq!(p.output_specs()[0].shape.dims(), [1, 1, 2 * pad + 1]);
    Ok(())
}

#[test]
#[cfg(target_os = "linux")]
fn compiled_padded_convolution_and_gradient_match_eager() -> Result<()> {
    let args = [
        sequence([1, 2, 2, 3])?,
        sequence([2, 1, 1, 3])?,
        sequence(2)?,
    ];
    let options = ConvOptions {
        padding: [0, 1],
        groups: 2,
        ..Default::default()
    };
    let p = make_ir(
        |a| Ok(vec![a[0].conv2d(&a[1], Some(&a[2]), options)?]),
        &args.each_ref().map(TensorSpec::of),
    )?;
    let expected = args[0].conv2d(&args[1], Some(&args[2]), options)?;
    equal(&p.compile()?.run(&args)?[0], &expected)?;
    let loss = make_ir(
        |a| Ok(vec![p.replay(a)?[0].square()?.sum_all()?]),
        p.inputs(),
    )?;
    let reference = grad_wrt(
        |a| {
            a[0].conv2d(&a[1], Some(&a[2]), options)?
                .square()?
                .sum_all()
        },
        [0, 1, 2],
    )?(&args)?;
    let actual = loss.grad()?.compile()?.run(&args)?;
    assert_eq!(actual.len(), 3);
    for (a, b) in actual.iter().zip(&reference) {
        equal(a, b)?;
    }
    Ok(())
}
