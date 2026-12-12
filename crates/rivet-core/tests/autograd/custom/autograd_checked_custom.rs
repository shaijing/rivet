#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, CustomJvp, CustomVjp, Tangent, custom_jvp, custom_vjp, grad, jvp,
        linearize_symbolic_many, vjp,
    },
};

const CPU: Device = Device::Cpu;

#[derive(Clone, Copy)]
enum Bad {
    Polynomial,
    Detached,
    Shifted,
    Shape,
}

impl Bad {
    fn evaluate(self, d: &Tensor) -> Result<Tensor> {
        match self {
            Self::Polynomial => {
                // Agrees with the identity at zero, to first order at zero
                // and on both scalar consistency probes (+/- 11/16).
                let q = d.square()?;
                d.add(&q.mul(&q.sub_scalar(121f64 / 256.)?)?)
            }
            Self::Detached => Ok(d.detach()),
            Self::Shifted => d.affine(2., 1.),
            Self::Shape => d.reshape(1),
        }
    }
}

impl CustomJvp for Bad {
    fn forward(&self, p: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(p.to_vec())
    }
    fn jvp(&self, _: &[Tensor], d: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(vec![self.evaluate(&d[0])?])
    }
}

impl CustomVjp for Bad {
    type Saved = ();
    fn forward(&self, p: &[Tensor]) -> Result<(Vec<Tensor>, ())> {
        Ok((p.to_vec(), ()))
    }
    fn backward(&self, _: &(), s: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(self.evaluate(&s[0])?)])
    }
    fn supports_higher_order(&self) -> bool {
        true
    }
}

#[test]
fn structural_checks_precede_both_automatic_transposes() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?;
    for bad in [Bad::Polynomial, Bad::Detached, Bad::Shifted, Bad::Shape] {
        let f = |t: &Tensor| Ok(custom_jvp(bad, std::slice::from_ref(t))?.remove(0));
        let g = |t: &Tensor| Ok(custom_vjp(bad, std::slice::from_ref(t))?.remove(0));
        for (error, op) in [
            (grad(f)(&x).unwrap_err(), "custom_jvp"),
            (jvp(g, &x, &x).unwrap_err(), "custom_vjp"),
        ] {
            assert!(
                matches!(error, Error::Autograd(e) if e.kind==AutogradErrorKind::SeedMismatch && e.op==op)
            );
        }
        assert_eq!(grad(Tensor::square)(&x)?.to_scalar::<f64>()?, 4.);
    }
    Ok(())
}

struct Select;
impl CustomJvp for Select {
    fn forward(&self, p: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(vec![p[1].index_select(&p[0], 0)?.square()?])
    }
    fn jvp(&self, p: &[Tensor], d: &[Tensor]) -> Result<Vec<Tensor>> {
        assert_eq!(d.len(), 1);
        Ok(vec![
            p[1].mul(&d[0])?.mul_scalar(2f64)?.index_select(&p[0], 0)?,
        ])
    }
}

impl CustomVjp for Select {
    type Saved = (Tensor, [Tensor; 1]);
    fn forward(&self, p: &[Tensor]) -> Result<(Vec<Tensor>, Self::Saved)> {
        Ok((CustomJvp::forward(self, p)?, (p[0].clone(), [p[1].clone()])))
    }
    fn backward(&self, (ids, [x]): &Self::Saved, s: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        let weights = x.zeros_like()?.index_add(ids, &s[0], 0)?;
        Ok(vec![None, Some(weights.mul(x)?.mul_scalar(2f64)?)])
    }
    fn supports_higher_order(&self) -> bool {
        true
    }
}

#[test]
fn integer_slots_and_transposes_preserve_mixed_outer_derivatives() -> Result<()> {
    let ids = Tensor::from_slice(&[1i64, 1, 0], 3, &CPU)?;
    let x = Tensor::from_slice(&[2f64, 3.], 2, &CPU)?;
    let v = Tensor::from_slice(&[1f64, -2.], 2, &CPU)?;
    let seed = Tensor::from_slice(&[3f64, -1., 3.], 3, &CPU)?;
    for reverse in [true, false] {
        let op = |p: &[Tensor]| {
            if reverse {
                custom_vjp(Select, p)
            } else {
                custom_jvp(Select, p)
            }
        };
        let f = |t: &Tensor| Ok(op(&[ids.clone(), t.clone()])?.remove(0));
        let dy = jvp(f, &x, &v)?.1;
        let dx = vjp(f, &x)?.1.apply(&seed)?;
        assert_eq!(dy.to_vec1::<f64>()?, [-12., -12., 4.]);
        assert_eq!(dx.to_vec1::<f64>()?, [12., 12.]);
        for value in [dy.mul(&seed)?, dx.mul(&v)?] {
            assert_eq!(value.sum_all()?.to_scalar::<f64>()?, -12.);
        }
        let (_, push) = linearize_symbolic_many(op, &[ids.clone(), x.clone()])?;
        assert!(matches!(
            push.apply(&[Tangent::NoTangent, Tangent::Zero])?[..],
            [Tangent::Zero]
        ));
        assert!(matches!(
            push.transpose(&[Tangent::Value(seed.clone())])?[..],
            [Tangent::NoTangent, Tangent::Value(_)]
        ));
        let df = grad(|t| f(t)?.sum_all());
        assert_eq!(grad(|t| df(t)?.sum_all())(&x)?.to_vec1::<f64>()?, [2., 4.]);
        assert_eq!(jvp(df, &x, &v)?.1.to_vec1::<f64>()?, [2., -8.]);
    }
    Ok(())
}

struct Captured(Tensor);

impl CustomVjp for Captured {
    type Saved = (Tensor, Tensor);

    fn forward(&self, inputs: &[Tensor]) -> Result<(Vec<Tensor>, Self::Saved)> {
        let x = &inputs[0];
        Ok((vec![x.square()?], (x.clone(), self.0.square()?)))
    }

    fn backward(&self, (x, factor): &Self::Saved, seeds: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(x.mul(factor)?.mul(&seeds[0])?)])
    }

    fn supports_higher_order(&self) -> bool {
        true
    }
}

#[test]
fn captured_coefficient_at_a_constant_inner_point_is_still_differentiable() -> Result<()> {
    let x = Tensor::full(2f64, (), &CPU)?;
    let coefficient = Tensor::full(3f64, (), &CPU)?;
    let slope = |c: &Tensor| {
        grad(|t| Ok(custom_vjp(Captured(c.clone()), std::slice::from_ref(t))?.remove(0)))(&x)
    };
    // slope(c) = 2 c², with the coefficient built inside the forward callback.
    assert_eq!(slope(&coefficient)?.to_scalar::<f64>()?, 18.);
    assert_eq!(grad(slope)(&coefficient)?.to_scalar::<f64>()?, 12.);
    assert_eq!(jvp(slope, &coefficient, &x)?.1.to_scalar::<f64>()?, 24.);
    assert_eq!(grad(grad(slope))(&coefficient)?.to_scalar::<f64>()?, 4.);
    Ok(())
}
