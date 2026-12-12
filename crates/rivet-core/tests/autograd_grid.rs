#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, GridPadding, GridSampleOptions, ResizeMode, Result, Tensor,
    autograd::{grad, grad_wrt, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn bilinear_weights_repeated_coordinates_and_cross_terms() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 8.], [1, 2, 2], &CPU)?;
    let q = Tensor::zeros([1, 2, 2], DType::F64, &CPU)?;
    let df = grad_wrt(
        |p| p[0].grid_sample_2d(&p[1], Default::default())?.sum_all(),
        [0, 1],
    )?;
    let first = df(&[x.clone(), q.clone()])?;
    assert_eq!(first[0].to_vec::<f64>()?, [0.5; 4]);
    assert_eq!(first[1].to_vec::<f64>()?, [3., 4., 3., 4.]);
    let dx = grad(|t| df(&[x.clone(), t.clone()])?[1].get_on_dim(2, 0)?.sum_all())(&q)?;
    assert_eq!(dx.to_vec::<f64>()?, [0., 4., 0., 4.]);
    let mixed = grad(|t| df(&[t.clone(), q.clone()])?[1].get_on_dim(2, 1)?.sum_all())(&x)?;
    assert_eq!(mixed.to_vec::<f64>()?, [-1., -1., 1., 1.]);
    Ok(())
}

#[test]
fn nearest_grid_derivative_is_zero_and_empty_batches_are_safe() -> Result<()> {
    let x = Tensor::ones([1, 2, 2], DType::F32, &CPU)?;
    let q = Tensor::from_slice(&[f32::NAN, 0., 3., -2.], [1, 2, 2], &CPU)?;
    let options = GridSampleOptions {
        mode: ResizeMode::Nearest,
        padding: GridPadding::Reflection,
        ..Default::default()
    };
    let f = |grid: &Tensor| x.grid_sample_2d(grid, options);
    let (_, pull) = vjp(f, &q)?;
    let seed = Tensor::ones([1, 1, 2], DType::F32, &CPU)?;
    assert_eq!(pull.apply(&seed)?.to_vec::<f32>()?, [0.; 4]);
    let empty = Tensor::zeros([0, 1, 2, 2], DType::F32, &CPU)?;
    let grid = Tensor::zeros([0, 1, 3, 2], DType::F32, &CPU)?;
    let g = grad(|input| input.grid_sample_2d(&grid, options)?.sum_all())(&empty)?;
    assert_eq!(g.shape(), empty.shape());
    Ok(())
}

#[test]
fn image_and_grid_cubic_through_repeated_transposes() -> Result<()> {
    let image = Tensor::from_slice(&[1f64, 2., 3., 8.], [1, 2, 2], &CPU)?;
    let direction = Tensor::from_slice(&[1f64, 1.], [1, 1, 2], &CPU)?;
    let t = Tensor::full(0.125f64, (), &CPU)?;
    // On this cell the interpolated value is t (3.5 + 7t + 4t²).
    let f = |v: &Tensor| {
        image
            .broadcast_mul(v)?
            .grid_sample_2d(&direction.broadcast_mul(v)?, Default::default())?
            .sum_all()
    };
    assert_eq!(grad(grad(grad(f)))(&t)?.to_scalar::<f64>()?, 24.);
    let loss = |v: &Tensor| f(v)?.square();
    let third = grad(grad(grad(loss)));
    let fourth = grad(third);
    assert_eq!(grad(grad(fourth))(&t)?.to_scalar::<f64>()?, 720. * 16.);
    Ok(())
}
