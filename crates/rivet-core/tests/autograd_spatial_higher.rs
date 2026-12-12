#![cfg(feature = "autograd")]

use rivet_core::{
    ConvOptions, Device, Pool2dOptions, Result, SpatialLayout, StftOptions, Tensor, autograd::grad,
};

fn check(value: Tensor, expected: f64) -> Result<()> {
    assert!(!value.requires_grad());
    let actual = value.to_scalar::<f64>()?;
    assert!(
        expected > 0. && (actual - expected).abs() <= expected * 1e-11,
        "{actual} != {expected}"
    );
    Ok(())
}

// The nonlinear input keeps the seed of the transposed map live. For an
// ordinary linear input and fixed direction that seed would be constant.
fn quartic(x: &Tensor, map: impl Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
    let energy = |x: &Tensor| map(x)?.square()?.sum_all();
    let scale = energy(x)?.to_scalar::<f64>()?;
    let loss = |t: &Tensor| energy(&x.broadcast_mul(&t.square()?)?);
    let t = Tensor::full(1.5f64, (), &Device::Cpu)?;
    let third = grad(grad(grad(loss)));
    check(third(&t)?, 36. * scale)?;
    check(grad(third)(&t)?, 24. * scale)
}

#[test]
fn linear_and_locally_linear_maps_preserve_adjoint_seeds() -> Result<()> {
    let data = Tensor::arange(1f64, 25., &Device::Cpu)?;
    let image = data.reshape([1, 2, 3, 4])?.permute(&[0, 2, 3, 1])?;
    let layout = SpatialLayout::ChannelsLast;
    let mut pool = Pool2dOptions::new([2, 2]);
    pool.layout = layout;
    pool.stride = [1, 1];
    quartic(&image, |x| x.avg_pool2d(pool, true))?;
    quartic(&image, |x| x.max_pool2d(pool))?;
    quartic(&image, |x| x.adaptive_avg_pool2d([2, 3], layout))?;
    quartic(&image, |x| x.adaptive_max_pool2d([2, 3], layout))?;
    quartic(&image, |x| x.upsample_bilinear2d([5, 2], false, layout))?;
    quartic(&data.reshape([4, 6])?, |x| {
        x.fold2d(
            [3, 4],
            [2, 2],
            ConvOptions {
                layout,
                ..Default::default()
            },
        )
    })?;
    quartic(&data, |x| x.rfft(-1, Some(25), Default::default()))?;
    quartic(&data, |x| x.stft(StftOptions::new(4), None))
}

fn bilinear(
    x: &Tensor,
    w: &Tensor,
    map: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<()> {
    let energy = |x: &Tensor, w: &Tensor| map(x, w)?.square()?.sum_all();
    let scale = energy(x, w)?.to_scalar::<f64>()?;
    let loss = |a: &Tensor, b: &Tensor| energy(&x.broadcast_mul(a)?, &w.broadcast_mul(b)?);
    let a = Tensor::full(1.5f64, (), &Device::Cpu)?;
    let b = Tensor::full(0.5f64, (), &Device::Cpu)?;
    let mixed = |a: &Tensor, b: &Tensor| grad(|t| grad(|s| loss(s, t))(a))(b);
    check(grad(|s| mixed(s, &b))(&a)?, 2. * scale)?;
    check(grad(|t| mixed(&a, t))(&b)?, 6. * scale)?;
    check(grad(|s| grad(|t| mixed(s, t))(&b))(&a)?, 4. * scale)?;
    check(
        grad(|s| grad(grad(|t| grad(|u| loss(u, t))(s)))(&b))(&a)?,
        4. * scale,
    )
}

#[test]
fn convolution_and_windowed_spectrum_mixed_partials() -> Result<()> {
    let x = Tensor::arange(1f64, 13., &Device::Cpu)?;
    let w = Tensor::arange(1f64, 5., &Device::Cpu)?;
    let image = x.reshape([3, 4, 1])?;
    let weight = w.reshape([1, 1, 2, 2])?;
    let opts = ConvOptions {
        layout: SpatialLayout::ChannelsLast,
        ..Default::default()
    };
    bilinear(&image, &weight, |x, w| x.conv2d(w, None, opts))?;
    bilinear(&image, &weight, |x, w| x.conv_transpose2d(w, None, opts))?;
    bilinear(&x, &w, |x, w| x.stft(StftOptions::new(5), Some(w)))
}

#[test]
fn nested_max_pool_uses_the_primal_winner() -> Result<()> {
    let x = Tensor::from_slice(&[1., 2., 3., 4f64], [1, 2, 2], &Device::Cpu)?;
    let h = x.affine(-1., 5.)?;
    let loss = |t: &Tensor| {
        x.add(&h.broadcast_mul(&t.square()?)?)?
            .max_pool2d(Pool2dOptions::new([2, 2]))?
            .square()?
            .sum_all()
    };
    // At t=1/2 the winner is the bottom right entry, (4+t²)².
    // The incoming direction instead reaches its maximum at the top left.
    check(
        grad(grad(grad(grad(loss))))(&Tensor::full(0.5f64, (), &Device::Cpu)?)?,
        24.,
    )
}
