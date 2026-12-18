//! Differentiate a vector-valued function in forward and reverse mode.
//! Run with `cargo run -p rivet-core --example jacobian_products`.

use rivet_core::{Device, Result, Tensor, jvp, linearize, vjp};

// f(x, y) = [x², xy, x + y]
fn features(input: &Tensor) -> Result<Tensor> {
    let x = input.get(0)?;
    let y = input.get(1)?;
    Tensor::stack(&[&x.square()?, &x.mul(&y)?, &x.add(&y)?], 0)
}

fn main() -> Result<()> {
    let input = Tensor::from_slice(&[2f64, 3.], 2, &Device::Cpu)?;

    // J has three rows and two columns. A direction has the input shape.
    let direction = Tensor::from_slice(&[1f64, -1.], 2, &Device::Cpu)?;
    let (output, jv) = jvp(features, &input, &direction)?;

    // A cotangent has the output shape. The pullback returns Jᵀw.
    let weights = Tensor::from_slice(&[1f64, 2., -1.], 3, &Device::Cpu)?;
    let (_, pullback) = vjp(features, &input)?;
    let jtw = pullback.call(&weights)?;
    println!("f(2, 3) = {:?}", output.to_vec1::<f64>()?);
    println!(
        "Jv = {:?}, Jᵀw = {:?}",
        jv.to_vec1::<f64>()?,
        jtw.to_vec1::<f64>()?
    );
    assert_eq!(jv.to_vec1::<f64>()?, [4., 1., 0.]);
    assert_eq!(jtw.to_vec1::<f64>()?, [9., 3.]);

    // For a small explicit Jacobian, reuse one linearization on the basis vectors.
    let (_, push) = linearize(features, &input)?;
    let ex = Tensor::from_slice(&[1f64, 0.], 2, &Device::Cpu)?;
    let ey = Tensor::from_slice(&[0f64, 1.], 2, &Device::Cpu)?;
    let jacobian = Tensor::stack(&[&push.call(&ex)?, &push.call(&ey)?], 1)?;
    println!("J = {:?}", jacobian.to_vec2::<f64>()?);
    assert_eq!(
        jacobian.mv(&direction)?.to_vec1::<f64>()?,
        jv.to_vec1::<f64>()?
    );
    assert_eq!(
        push.transpose().call(&weights)?.to_vec1::<f64>()?,
        jtw.to_vec1::<f64>()?
    );
    Ok(())
}
