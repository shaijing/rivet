#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{grad, jvp, vjp},
};

const CPU: Device = Device::Cpu;

#[test]
fn fourth_product_partial_survives_four_zeros() -> Result<()> {
    let zero = Tensor::full(0f64, (), &CPU)?;
    let f = |t: &Tensor| {
        let x = t.broadcast_as([2, 4])?.t()?;
        x.prod_keepdim(0)?.sum_all()?.add(&x.cumprod(0)?.sum_all()?)
    };
    // 2 (t + t² + t³ + 2 t⁴)
    let third = grad(grad(grad(f)));
    assert_eq!(third(&zero)?.to_scalar::<f64>()?, 12.);
    assert_eq!(grad(&third)(&zero)?.to_scalar::<f64>()?, 96.);
    assert_eq!(
        jvp(&third, &zero, &zero.ones_like()?)?
            .1
            .to_scalar::<f64>()?,
        96.
    );
    Ok(())
}

#[test]
fn variance_seed_and_zero_standard_deviation_keep_their_contracts() -> Result<()> {
    let t = Tensor::full(2f32, (), &CPU)?;
    let a = Tensor::from_slice(&[1f32, -1., 0.], 3, &CPU)?;
    let f = |z: &Tensor| a.broadcast_mul(z)?.var(0)?.square();
    assert_eq!(grad(grad(grad(grad(f))))(&t)?.to_scalar::<f32>()?, 24.);
    let constant = |z: &Tensor| z.broadcast_as(4)?.std(0);
    assert_eq!(grad(grad(grad(constant)))(&t)?.to_scalar::<f32>()?, 0.);
    Ok(())
}

#[test]
fn standard_deviation_has_nonzero_third_and_fourth_derivatives() -> Result<()> {
    let t = Tensor::full(1f64, (), &CPU)?;
    for offset in [0f64, 1e15] {
        let f = |z: &Tensor| {
            let one = z.ones_like()?;
            Tensor::stack(&[z, &z.neg()?, &one, &one.neg()?], 0)?
                .add_scalar(offset)?
                .std_with_correction(0, 2)
        };
        // sqrt(1+t²)
        let third = grad(grad(grad(f)));
        assert!((third(&t)?.to_scalar::<f64>()? + 3. / 2f64.powf(2.5)).abs() < 1e-12);
        assert!((grad(third)(&t)?.to_scalar::<f64>()? - 9. / 2f64.powf(3.5)).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn differentiating_the_seed_preserves_the_primal() -> Result<()> {
    let t = Tensor::full(2f64, (), &CPU)?;
    let from_seed = |x: &Tensor| {
        let xs = x.broadcast_as(4)?;
        grad(|g| vjp(Tensor::prod_all, &xs)?.1.apply(g)?.sum_all())(x)
    };
    // d/dg sum(J(x)^T g) = 4 x³
    assert_eq!(grad(grad(from_seed))(&t)?.to_scalar::<f64>()?, 48.);
    Ok(())
}
