//! Run with `cargo run -p rivet-core --features autograd --example curvature_regularization`.
//! Compare ||H v||₂ with ||H||_F, including the chain rule when v depends on x.

use rivet_core::{
    Device, Result, Tensor,
    autograd::{hessian, hvp, value_and_grad},
};
use std::cell::RefCell;

// f(x) = (xᵀx)² / 4, so H = r I + 2 x xᵀ with r = xᵀx.
fn energy(x: &Tensor) -> Result<Tensor> {
    x.square()?.sum_all()?.square()?.mul_scalar(0.25f64)
}

fn check(label: &str, actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-10,
        "{label}: got {actual}, expected {expected}"
    );
}

fn run(verbose: bool) -> Result<()> {
    let p = [1.0_f64, -2.0];
    let r = p[0] * p[0] + p[1] * p[1];
    let x = Tensor::from_slice(&p, 2, &Device::Cpu)?;
    let watched = RefCell::new(vec![x.weak_storage()]);

    let verify = |label: &str,
                  curvature: &dyn Fn(&Tensor) -> Result<Tensor>,
                  expected: f64,
                  gradient: [f64; 2]|
     -> Result<()> {
        let (loss, dx) = value_and_grad(|t| {
            let c = curvature(t)?;
            watched.borrow_mut().push(c.weak_storage());
            c.square()?.sum_all()?.sqrt()
        })(&x)?;
        watched
            .borrow_mut()
            .extend([loss.weak_storage(), dx.weak_storage()]);
        let value = loss.to_scalar::<f64>()?;
        let actual = dx.to_vec::<f64>()?;
        check(label, value, expected);
        assert_eq!(actual.len(), gradient.len());
        for (&a, b) in actual.iter().zip(gradient) {
            check(label, a, b);
        }
        if verbose {
            println!("{label}: norm = {value:.8}, gradient = {actual:?}");
        }
        Ok(())
    };

    // Fixed v: ||Hv||² = r² ||v||² + 8 r (xᵀv)².
    for (label, v) in [("fixed e1", [1., 0.]), ("fixed v = copy of x", p)] {
        let direction = Tensor::from_slice(&v, 2, &Device::Cpu)?;
        watched.borrow_mut().push(direction.weak_storage());
        let s = v[0] * v[0] + v[1] * v[1];
        let d = p[0] * v[0] + p[1] * v[1];
        let norm = (r * r * s + 8. * r * d * d).sqrt();
        let gradient =
            std::array::from_fn(|i| ((2. * r * s + 8. * d * d) * p[i] + 8. * r * d * v[i]) / norm);
        verify(label, &|t| hvp(energy, t, &direction), norm, gradient)?;
    }

    // Same direction value as above, but now H(x)x = 3 r x.
    verify(
        "live v = x",
        &|t| hvp(energy, t, t),
        3. * r * r.sqrt(),
        p.map(|a| 9. * r.sqrt() * a),
    )?;

    // In two dimensions H has eigenvalues r and 3r.
    let scale = 10f64.sqrt();
    verify(
        "Hessian",
        &hessian(energy),
        scale * r,
        p.map(|a| 2. * scale * a),
    )?;

    drop(x);
    for storage in watched.into_inner() {
        assert!(storage.upgrade().is_none(), "tensor storage still retained");
    }
    Ok(())
}

fn main() -> Result<()> {
    for i in 0..32 {
        run(i == 0)?;
    }
    println!("All watched tensor allocations released after each of 32 iterations.");
    Ok(())
}
