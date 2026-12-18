//! First and second derivatives of f(x) = x³ - 2x.
//! Run with `cargo run -p rivet-core --example grad`.

use rivet_core::{Device, Result, Tensor, grad, value_and_grad};

fn polynomial(x: &Tensor) -> Result<Tensor> {
    x.powf(3.)?.sub(&x.mul_scalar(2f64)?)
}

fn main() -> Result<()> {
    // Shape () denotes a scalar. grad requires a scalar output.
    let x = Tensor::full(3f64, (), &Device::Cpu)?;
    let (value, first) = value_and_grad(polynomial, &x)?;

    // Keep the first derivative as a tensor so the outer grad can trace it.
    let second = grad(|t| grad(polynomial, t), &x)?;

    let value = value.to_scalar::<f64>()?;
    let first = first.to_scalar::<f64>()?;
    let second = second.to_scalar::<f64>()?;
    println!("f(3) = {value}, f'(3) = {first}, f''(3) = {second}");
    assert_eq!((value, first, second), (21., 25., 18.));
    Ok(())
}
