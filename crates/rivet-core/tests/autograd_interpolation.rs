#![cfg(feature = "autograd")]

use rivet_core::{
    ConvOptions, DType, Device, ResizeMode, ResizeOptions, Result, SpatialLayout, Tensor,
    autograd::{grad, vjp},
};
const CPU: Device = Device::Cpu;

fn sample(shape: &[usize], dtype: DType) -> Result<Tensor> {
    let count = shape.iter().product::<usize>();
    let dims = shape.iter().rev().copied().collect::<Vec<_>>();
    let axes = (0..shape.len()).rev().collect::<Vec<_>>();
    Tensor::from_exact_iter((0..count).map(|i| (0.678 * i as f64).cos()), dims, &CPU)?
        .to_dtype(dtype)?
        .permute(&axes)
}

fn close(a: f64, b: f64, dtype: DType) {
    let tol = if dtype == DType::F32 { 5e-5 } else { 1e-10 };
    assert!((a - b).abs() <= tol * (1. + b.abs()), "{a} != {b}");
}

fn linear(x: &Tensor, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
    let (value, pb) = vjp(&f, x)?;
    let seed = sample(value.dims(), x.dtype())?;
    let dx = pb.apply(&seed)?;
    let dot = |x: &Tensor, y: &Tensor| {
        x.to_dtype(DType::F64)?
            .mul(&y.to_dtype(DType::F64)?)?
            .sum_all()?
            .to_scalar::<f64>()
    };
    assert_eq!(dx.dims(), x.dims());
    close(dot(&value, &seed)?, dot(x, &dx)?, x.dtype());
    let h = x.affine(-1.5, 0.75)?;
    let actual = grad(|g| vjp(&f, x)?.1.apply(g)?.mul(&h)?.sum_all())(&seed)?;
    let expected = f(&h)?;
    assert_eq!(actual.shape(), expected.shape());
    let values = |x: &Tensor| x.to_dtype(DType::F64)?.to_vec::<f64>();
    for (a, b) in values(&actual)?.into_iter().zip(values(&expected)?) {
        close(a, b, x.dtype());
    }
    Ok(())
}

#[test]
fn resize_modes_and_layouts_have_linear_adjoints() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for layout in [SpatialLayout::ChannelsFirst, SpatialLayout::ChannelsLast] {
            let image = sample(&[2, 3, 4, 5], dtype)?;
            let signal = sample(&[2, 5], dtype)?;
            let (x, s) = if layout == SpatialLayout::ChannelsLast {
                (image.permute(&[0, 2, 3, 1])?, signal.t()?)
            } else {
                (image, signal)
            };
            for (mode, align_corners, antialias) in [
                (ResizeMode::Nearest, false, false),
                (ResizeMode::NearestExact, false, false),
                (ResizeMode::Linear, false, false),
                (ResizeMode::Linear, true, false),
                (ResizeMode::Linear, false, true),
            ] {
                let opts = ResizeOptions {
                    mode,
                    align_corners,
                    antialias,
                    layout,
                };
                for size in [[7, 2], [2, 8], [1, 1]] {
                    linear(&x, |t| t.interpolate2d(size, opts))?;
                    linear(&s, |t| t.interpolate1d(size[1], opts))?;
                }
            }
            linear(&x, |t| t.upsample_bilinear2d([8, 7], true, layout))?;
            linear(&x, |t| t.upsample_nearest2d([8, 7], layout))?;
            linear(&s, |t| t.upsample_nearest1d(7, layout))?;
        }
    }
    Ok(())
}

#[test]
fn fold_is_unfold_adjoint_for_overlaps_gaps_and_empty_windows() -> Result<()> {
    let x = sample(&[2, 5], DType::F64)?;
    for (width, step) in [(2, 1), (2, 3), (0, 1)] {
        let w = x.unfold(1, width, step)?;
        linear(&w, |t| t.fold(1, 5, step))?;
        let (_, pb) = vjp(|t| t.fold(1, 5, step), &w)?;
        assert_eq!(pb.apply(&x)?.to_vec::<f64>()?, w.to_vec::<f64>()?);
    }
    // A valid one-window fold need not multiply an unused stride by MAX.
    let w = sample(&[1, 1], DType::F64)?;
    let (_, pb) = vjp(|t| t.fold(0, 1, usize::MAX), &w)?;
    let seed = Tensor::ones([1, 2], DType::F64, &CPU)?.get_on_dim(1, 0)?;
    assert_eq!(pb.apply(&seed)?.to_vec::<f64>()?, [1.]);
    Ok(())
}

#[test]
fn fold2d_padding_stride_and_dilation() -> Result<()> {
    for layout in [SpatialLayout::ChannelsFirst, SpatialLayout::ChannelsLast] {
        let options = ConvOptions {
            stride: [2, 1],
            padding: [1, 2],
            dilation: [2, 1],
            layout,
            ..Default::default()
        };
        // Height 5, width 4 give 3 by 7 windows, each spanning 2x2 taps.
        for shape in [vec![8, 21], vec![2, 8, 21], vec![0, 8, 21], vec![2, 0, 21]] {
            let x = sample(&shape, DType::F64)?;
            linear(&x, |t| t.fold2d([5, 4], [2, 2], options))?;
        }
    }
    Ok(())
}

#[test]
fn image_values_are_released_while_pullback_is_alive() -> Result<()> {
    let x = sample(&[2, 3, 4], DType::F32)?;
    let storage = x.weak_storage();
    let (_, pb) = vjp(
        |t| t.upsample_nearest2d([6, 8], SpatialLayout::ChannelsFirst),
        &x,
    )?;
    drop(x);
    assert!(storage.upgrade().is_none());
    let dx = pb.apply(&Tensor::ones([2, 6, 8], DType::F32, &CPU)?)?;
    assert_eq!(dx.to_vec::<f32>()?, [4.; 24]);
    let empty = sample(&[0, 2, 3, 4], DType::F64)?;
    linear(&empty, |t| {
        t.interpolate2d([2, 7], ResizeOptions::default())
    })
}
