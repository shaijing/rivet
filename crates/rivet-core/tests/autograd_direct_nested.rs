#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{LinearMap, TensorSpec, grad_wrt, jvp_many, linearize, make_ir},
};

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}

fn contract(map: LinearMap, reverse: bool, slot: &Tensor) -> Result<Tensor> {
    let op = if reverse { map.transpose()? } else { map };
    Ok(op.apply(std::slice::from_ref(slot))?.remove(0))
}

#[test]
fn cube_tracks_the_point_and_each_explicit_direction_or_seed() -> Result<()> {
    let inputs = [scalar(2.)?, scalar(5.)?];
    let pair = make_ir(
        |a| Ok(vec![a[0].square()?.mul(&a[0])?]),
        &[TensorSpec::of(&inputs[0])],
    )?
    .linearize()?;
    for staged in [false, true] {
        for reverse in [false, true] {
            let f = |xs: &[Tensor]| {
                let map = if staged {
                    pair.run(&xs[..1])?.1
                } else {
                    linearize(|x| x.square()?.mul(x), &xs[0])?.1.verified()?
                };
                contract(map, reverse, &xs[1])
            };
            // D(3 x² w)[v,dw] = 6 x v w + 3 x² dw.
            for (v, dw, expected) in [(3., 0., 180.), (0., 7., 84.), (3., 7., 264.)] {
                let (y, dy) = jvp_many(|xs| Ok(vec![f(xs)?]), &inputs, &[scalar(v)?, scalar(dw)?])?;
                assert_eq!(y[0].to_scalar::<f64>()?, 60.);
                assert_eq!(dy[0].to_scalar::<f64>()?, expected);
            }
            let gradients = grad_wrt(f, [0, 1])?(&inputs)?;
            assert_eq!(gradients[0].to_scalar::<f64>()?, 60.);
            assert_eq!(gradients[1].to_scalar::<f64>()?, 12.);
        }
    }
    Ok(())
}

// Modes are ordered from innermost to outermost. Every layer must freeze
// and execute a verified map, including the layers after a zero result.
fn nested(
    first: &dyn Fn(&Tensor) -> Result<LinearMap>,
    x: &Tensor,
    modes: &[bool],
) -> Result<Tensor> {
    let (&reverse, inner) = modes.split_last().unwrap();
    let map = if inner.is_empty() {
        first(x)?
    } else {
        linearize(|t| nested(first, t, inner), x)?.1.verified()?
    };
    contract(map, reverse, &scalar(1.)?)
}

#[test]
fn quartic_all_forward_reverse_orders_through_two_zeros() -> Result<()> {
    let x = scalar(2.)?;
    let pair = make_ir(
        |a| Ok(vec![a[0].square()?.square()?]),
        &[TensorSpec::of(&x)],
    )?
    .linearize()?;
    for staged in [false, true] {
        let first = |t: &Tensor| {
            if staged {
                Ok(pair.run(std::slice::from_ref(t))?.1)
            } else {
                linearize(|u| u.square()?.square(), t)?.1.verified()
            }
        };
        for (i, expected) in [32., 48., 48., 24., 0., 0.].into_iter().enumerate() {
            for bits in 0..(1 << (i + 1)) {
                let modes = (0..=i).map(|j| bits & (1 << j) != 0).collect::<Vec<_>>();
                assert_eq!(
                    nested(&first, &x, &modes)?.to_scalar::<f64>()?,
                    expected,
                    "staged={staged}, reverse={modes:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn exponential_has_a_nonzero_ninth_derivative() -> Result<()> {
    let x = scalar(0.5)?;
    let pair = make_ir(|a| Ok(vec![a[0].exp()?]), &[TensorSpec::of(&x)])?.linearize()?;
    for staged in [false, true] {
        let first = |t: &Tensor| {
            if staged {
                Ok(pair.run(std::slice::from_ref(t))?.1)
            } else {
                linearize(Tensor::exp, t)?.1.verified()
            }
        };
        for modes in [[false; 9], [true; 9], std::array::from_fn(|i| i % 2 == 0)] {
            let d = nested(&first, &x, &modes)?.to_scalar::<f64>()?;
            assert!(
                (d - 0.5f64.exp()).abs() < 1e-13,
                "staged={staged}, reverse={modes:?}, d={d}"
            );
        }
    }
    Ok(())
}
