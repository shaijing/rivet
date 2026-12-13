//! Run with `cargo run -p rivet-core --features autograd --example pinn`.
//!
//! A single sine neuron u(x) = sin(w x) models the 1D Poisson problem
//! -u'' = sin(x) on (0, pi), with u(0) = u(pi) = 0 at the solution w = 1.
//! We isolate the interior residual loss and check it away from the solution.

use rivet_core::{
    Device, Result, Tensor,
    autograd::{grad, value_and_grad},
};

const POINTS: [f64; 4] = [0.25, 0.75, 1.5, 2.5];

fn curvature(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let u = |x: &Tensor| w.mul(x)?.sin();
    grad(grad(u))(x)
}

fn physics_loss(w: &Tensor) -> Result<Tensor> {
    let mut sum = Tensor::full(0f64, (), &Device::Cpu)?;
    for x in POINTS {
        let position = Tensor::full(x, (), &Device::Cpu)?;
        let residual = curvature(&position, w)?.add_scalar(x.sin())?;
        sum = sum.add(&residual.square()?)?;
    }
    sum.div_scalar(POINTS.len() as f64)
}

fn check(name: &str, actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-10,
        "{name}: got {actual}, expected {expected}"
    );
}

fn main() -> Result<()> {
    let w = 1.3_f64;
    let weight = Tensor::full(w, (), &Device::Cpu)?;
    // The outer transform differentiates through both spatial gradients.
    let (loss, dw) = value_and_grad(physics_loss)(&weight)?;
    let mut expected_loss = 0.;
    let mut expected_dw = 0.;
    for x in POINTS {
        let position = Tensor::full(x, (), &Device::Cpu)?;
        let mixed = grad(|w| curvature(&position, w))(&weight)?.to_scalar::<f64>()?;

        // u_xx = -w² sin(wx). Differentiate both the amplitude and the phase.
        let (sin, cos) = (w * x).sin_cos();
        let u_xxw = -2. * w * sin - w * w * x * cos;
        check("u_xxw", mixed, u_xxw);
        println!("x = {x:.2}  u_xxw = {mixed:.8}");

        let residual = x.sin() - w * w * sin;
        expected_loss += residual * residual;
        expected_dw += 2. * residual * u_xxw;
    }
    let n = POINTS.len() as f64;
    let loss = loss.to_scalar::<f64>()?;
    let dw = dw.to_scalar::<f64>()?;
    check("loss", loss, expected_loss / n);
    check("dL/dw", dw, expected_dw / n);
    println!("w = {w}  loss = {loss:.8}  dL/dw = {dw:.8}");
    Ok(())
}
