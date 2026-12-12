#![cfg(feature = "autograd")]

use rivet_core::{
    ConvOptions, Device, GridSampleOptions, Pool2dOptions, Result, SpatialLayout, StftOptions,
    Tensor,
    autograd::{grad, linearize},
};

const CPU: Device = Device::Cpu;

fn direct(f: impl Fn(&Tensor) -> Result<Tensor>, x: &Tensor, d: &Tensor) -> Result<Tensor> {
    let (_, lin) = linearize(f, x)?;
    let (mut values, stats) = lin.apply_with_stats(std::slice::from_ref(d))?;
    assert!(stats.direct > 0);
    assert!(stats.local_transposes.is_empty(), "{stats:?}");
    assert_eq!(stats.basis_rows, 0);
    Ok(values.remove(0))
}

// For a map A(t) homogeneous of degree two the energy is quartic. Exercise
// the JVP of its pullback and differentiate through the direction itself.
fn quadratic(f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
    let one = Tensor::full(1f64, (), &CPU)?;
    let primal = f(&one)?;
    let tangent = direct(&f, &one, &one)?;
    assert_eq!(tangent.shape(), primal.shape());
    for (a, b) in tangent
        .to_vec::<f64>()?
        .into_iter()
        .zip(primal.to_vec::<f64>()?)
    {
        assert!((a - 2. * b).abs() < 1e-10 * (1. + b.abs()));
    }
    let energy = |t: &Tensor| f(t)?.square()?.sum_all();
    let c = energy(&one)?.to_scalar::<f64>()?;
    let action = |t: &Tensor| direct(grad(energy), t, t);
    assert!(c > 0.);
    assert!((action(&one)?.to_scalar::<f64>()? / c - 12.).abs() < 1e-10);
    assert!((grad(action)(&one)?.to_scalar::<f64>()? / c - 36.).abs() < 1e-10);
    Ok(())
}

#[test]
fn direct_spatial_maps_and_transposes() -> Result<()> {
    let data = Tensor::arange(1f64, 25., &CPU)?;
    let x = data.reshape([1, 2, 3, 4])?.permute(&[0, 2, 3, 1])?;
    let layout = SpatialLayout::ChannelsLast;
    let opts = ConvOptions {
        layout,
        ..Default::default()
    };
    let w = Tensor::arange(1f64, 17., &CPU)?.reshape([2, 2, 2, 2])?;
    let b = Tensor::from_slice(&[1f64, -2.], 2, &CPU)?;
    quadratic(|t| {
        x.broadcast_mul(t)?.conv2d(
            &w.broadcast_mul(t)?,
            Some(&b.broadcast_mul(&t.square()?)?),
            opts,
        )
    })?;
    quadratic(|t| {
        x.broadcast_mul(t)?
            .conv_transpose2d(&w.broadcast_mul(t)?, None, opts)
    })?;
    let mut pool = Pool2dOptions::new([2, 2]);
    pool.layout = layout;
    quadratic(|t| x.broadcast_mul(&t.square()?)?.max_pool2d(pool))?;
    quadratic(|t| {
        x.broadcast_mul(&t.square()?)?
            .adaptive_avg_pool2d([2, 3], layout)
    })?;
    quadratic(|t| {
        x.broadcast_mul(&t.square()?)?
            .upsample_bilinear2d([7, 9], false, layout)
    })?;
    quadratic(|t| {
        data.reshape([4, 6])?
            .broadcast_mul(&t.square()?)?
            .fold2d([3, 4], [2, 2], opts)
    })?;
    quadratic(|t| {
        data.broadcast_mul(&t.square()?)?
            .rfft(-1, Some(25), Default::default())
    })?;
    quadratic(|t| {
        data.broadcast_mul(t)?
            .stft(StftOptions::new(5), Some(&b.broadcast_mul(t)?))
    })
}

#[test]
fn grid_sampling_directions_and_mixed_coordinate_slots() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 8.], [2, 2, 1], &CPU)?;
    let opts = GridSampleOptions {
        layout: SpatialLayout::ChannelsLast,
        ..Default::default()
    };
    let sample = |t: &Tensor| {
        x.broadcast_mul(t)?
            .grid_sample_2d(&t.broadcast_as([1, 1, 2])?, opts)?
            .sum_all()
    };
    let x0 = Tensor::full(0.125f64, (), &CPU)?;
    let one = x0.ones_like()?;
    // A(t) = 3.5t + 7t² + 4t³ on this interpolation cell.
    let first = |t: &Tensor| direct(sample, t, &one);
    let second = |t: &Tensor| direct(first, t, &one);
    assert_eq!(first(&x0)?.to_scalar::<f64>()?, 5.4375);
    assert_eq!(second(&x0)?.to_scalar::<f64>()?, 17.);
    assert_eq!(direct(second, &x0, &one)?.to_scalar::<f64>()?, 24.);
    assert_eq!(
        direct(grad(grad(sample)), &x0, &one)?.to_scalar::<f64>()?,
        24.
    );
    assert_eq!(grad(second)(&x0)?.to_scalar::<f64>()?, 24.);
    Ok(())
}
