#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, CustomJvp, CustomVjp, custom_jvp, custom_vjp, grad, jvp, linearize,
        no_grad, vjp_many,
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};
const CPU: Device = Device::Cpu;

struct Pair(Arc<AtomicUsize>);

impl CustomVjp for Pair {
    type Saved = (Tensor, Tensor);
    fn forward(&self, p: &[Tensor]) -> Result<(Vec<Tensor>, Self::Saved)> {
        Ok((
            vec![p[0].mul(&p[1])?, p[0].add(&p[1])?],
            (p[0].clone(), p[1].clone()),
        ))
    }
    fn backward(&self, (x, y): &Self::Saved, g: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        self.0.fetch_add(1, Relaxed);
        Ok(vec![
            Some(g[0].mul(y)?.add(&g[1])?),
            Some(g[0].mul(x)?.add(&g[1])?),
        ])
    }
    fn supports_higher_order(&self) -> bool {
        true
    }
}

#[test]
fn one_backward_combines_output_seeds_and_repeated_inputs() -> Result<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let x = Tensor::full(2f64, (), &CPU)?.require_grad()?;
    let y = Tensor::full(3f64, (), &CPU)?.require_grad()?;
    let f = |p: &[Tensor]| custom_vjp(Pair(calls.clone()), p);
    let (out, pb) = vjp_many(f, &[x.clone(), y.clone()])?;
    assert_eq!(out[0].to_scalar::<f64>()?, 6.);
    let seeds = [
        Tensor::full(4f64, (), &CPU)?,
        Tensor::full(-1f64, (), &CPU)?,
    ];
    let g = pb.apply(&seeds)?;
    assert_eq!(g[0].to_scalar::<f64>()?, 11.);
    assert_eq!(g[1].to_scalar::<f64>()?, 7.);
    assert_eq!(calls.load(Relaxed), 1);
    let repeated = f(&[x.clone(), x.clone()])?;
    repeated[0].add(&repeated[0])?.backward()?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 8.);
    assert!(y.grad()?.is_none());
    assert_eq!(calls.load(Relaxed), 2);
    let df = grad(|t| {
        let out = f(&[t.clone(), t.clone()])?;
        out[0].add(&out[1])
    });
    assert_eq!(grad(df)(&x)?.to_scalar::<f64>()?, 2.);
    assert!(!no_grad(|| f(&[x.clone(), y.clone()]))?[0].requires_grad());
    Ok(())
}

struct Reverse;
impl CustomVjp for Reverse {
    type Saved = Tensor;
    fn forward(&self, p: &[Tensor]) -> Result<(Vec<Tensor>, Tensor)> {
        Ok((vec![p[0].square()?, p[1].clone()], p[0].clone()))
    }
    fn backward(&self, x: &Tensor, g: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(g[0].mul(x)?.affine(2., 0.)?), None])
    }
}

#[test]
fn mixed_dtypes_optional_gradients_and_explicit_order_rejection() -> Result<()> {
    let a = Tensor::from_slice(&[2f32, 3.], 2, &CPU)?;
    let b = Tensor::full(4f64, (), &CPU)?;
    let (_, pb) = vjp_many(|p| custom_vjp(Reverse, p), &[a.clone(), b.clone()])?;
    let grads = pb.apply(&[a.clone(), b.clone()])?;
    assert_eq!(grads[0].to_vec::<f32>()?, [8., 18.]);
    assert_eq!(grads[1].to_scalar::<f64>()?, 0.);
    let df = grad(|t| custom_vjp(Reverse, &[t.clone(), b.clone()])?[0].sum_all());
    let error = grad(|t| df(t)?.sum_all())(&a).unwrap_err();
    assert!(
        matches!(error,Error::Autograd(e) if e.kind==AutogradErrorKind::HigherOrderUnsupported)
    );
    Ok(())
}

struct Tangent;
impl CustomJvp for Tangent {
    fn forward(&self, p: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(vec![p[0].square()?])
    }
    fn jvp(&self, p: &[Tensor], d: &[Tensor]) -> Result<Vec<Tensor>> {
        // Override the slope to distinguish the custom path from square's default.
        Ok(vec![p[0].mul(&d[0])?.affine(3., 0.)?])
    }
}

#[test]
fn custom_jvp_defines_reverse_linearization_and_second_derivative() -> Result<()> {
    let f = |t: &Tensor| Ok(custom_jvp(Tangent, std::slice::from_ref(t))?.remove(0));
    let x = Tensor::full(2f64, (), &CPU)?;
    let h = Tensor::full(5f64, (), &CPU)?;
    let (y, dy) = jvp(f, &x, &h)?;
    assert_eq!(y.to_scalar::<f64>()?, 4.);
    assert_eq!(dy.to_scalar::<f64>()?, 30.);
    assert_eq!(grad(f)(&x)?.to_scalar::<f64>()?, 6.);
    assert_eq!(grad(grad(f))(&x)?.to_scalar::<f64>()?, 3.);
    let (_, linear) = linearize(f, &x)?;
    assert_eq!(linear.apply_one(&x.zeros_like()?)?.to_scalar::<f64>()?, 0.);
    assert_eq!(linear.apply_one(&h)?.to_scalar::<f64>()?, 30.);
    Ok(())
}

struct Invalid(u8);
impl CustomJvp for Invalid {
    fn forward(&self, p: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(p.to_vec())
    }
    fn jvp(&self, _: &[Tensor], d: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(vec![match self.0 {
            0 => d[0].square()?,
            1 => d[0].add_scalar(1f64)?,
            2 => d[0].detach(),
            _ => Tensor::ones(2, DType::F64, &CPU)?,
        }])
    }
}

#[test]
fn custom_jvp_rejects_nonlinear_shifted_detached_or_misshapen_tangents() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?.require_grad()?;
    for kind in 0..4 {
        let error = custom_jvp(Invalid(kind), std::slice::from_ref(&x)).unwrap_err();
        assert!(matches!(error, Error::Autograd(e) if e.kind==AutogradErrorKind::SeedMismatch));
    }
    assert!(x.grad()?.is_none());
    Ok(())
}

#[test]
fn sweep_reports_the_transpose_of_a_user_reverse_rule() -> Result<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let x = Tensor::full(2f64, (), &CPU)?;
    let (_, lin) = rivet_core::autograd::linearize_many(
        |p| custom_vjp(Pair(calls.clone()), p),
        &[x.clone(), x.clone()],
    )?;
    for n in 1..=2 {
        let (d, stats) = lin.apply_with_stats(&[x.clone(), x.clone()])?;
        assert_eq!(stats.local_transposes, ["custom_vjp"]);
        assert_eq!(stats.basis_rows, 0);
        assert_eq!(d[0].to_scalar::<f64>()?, 8.);
        assert_eq!(d[1].to_scalar::<f64>()?, 4.);
        assert_eq!(calls.load(Relaxed), n);
    }
    Ok(())
}
