//! Learn a slope and bias with gradient descent on mean squared error.
//! Run with `cargo run -p rivet-core --example linear_regression`.

use rivet_core::{Device, Result, Tensor, value_and_grad};

fn main() -> Result<()> {
    // Five samples from y = 2x + 1.
    let x = Tensor::from_slice(&[-2f64, -1., 0., 1., 2.], 5, &Device::Cpu)?;
    let y = Tensor::from_slice(&[-3f64, -1., 1., 3., 5.], 5, &Device::Cpu)?;
    let zero = Tensor::full(0f64, (), &Device::Cpu)?;
    let mut params = (zero.clone(), zero);

    // Broadcasting applies the same two scalar parameters to every sample.
    let loss = |(slope, bias): &(Tensor, Tensor)| {
        let prediction = x.broadcast_mul(slope)?.broadcast_add(bias)?;
        prediction.sub(&y)?.square()?.mean_all()
    };

    let rate = 0.2f64;
    for step in 0..30 {
        let (mse, (dw, db)) = value_and_grad(loss, &params)?;
        if step % 5 == 0 {
            println!("step {step:2}  MSE = {:.3e}", mse.to_scalar::<f64>()?);
        }
        let (slope, bias) = params;
        params = (
            slope.sub(&dw.mul_scalar(rate)?)?,
            bias.sub(&db.mul_scalar(rate)?)?,
        );
    }

    let slope = params.0.to_scalar::<f64>()?;
    let bias = params.1.to_scalar::<f64>()?;
    println!("fitted line y = {slope:.6}x + {bias:.6}");
    assert!((slope - 2.).abs() < 1e-6 && (bias - 1.).abs() < 1e-6);
    Ok(())
}
