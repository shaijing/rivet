//! Compute a Hessian-vector product by differentiating the gradient.
//! Run with `cargo run -p rivet-core --example hessian_vector`.

use rivet_core::{Device, Result, Tensor, grad, jvp};

fn main() -> Result<()> {
    let a = Tensor::from_slice(&[1f64, 2., 3., 1., 0., 1.], (3, 2), &Device::Cpu)?;
    let b = Tensor::from_slice(&[1f64, 0., 2.], 3, &Device::Cpu)?;
    let x = Tensor::from_slice(&[1f64, 1.], 2, &Device::Cpu)?;
    let v = Tensor::from_slice(&[2f64, -1.], 2, &Device::Cpu)?;

    // Only x varies in L(x) = ½ ||Ax - b||². The closure captures A and b.
    let loss = |x: &Tensor| a.mv(x)?.sub(&b)?.square()?.sum_all()?.mul_scalar(0.5f64);
    let (gradient, hv) = jvp(|x| grad(loss, x), &x, &v)?;

    println!("gradient = {:?}", gradient.to_vec1::<f64>()?);
    println!("Hv = {:?}", hv.to_vec1::<f64>()?);
    // For least squares, Hv = Aᵀ(Av). Neither computation forms the Hessian.
    let expected = a.t()?.mv(&a.mv(&v)?)?;
    assert_eq!(hv.to_vec1::<f64>()?, expected.to_vec1::<f64>()?);
    Ok(())
}
