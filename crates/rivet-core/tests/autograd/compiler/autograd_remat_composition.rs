#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, RandomKey, Result, Tensor,
    autograd::{
        CustomJvp, CustomVjp, ParallelOptions, TensorSpec, backward_many, checkpoint, custom_jvp,
        custom_vjp, grad, graph, is_grad_enabled, jvp, make_ir, parallel_backward, scan,
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &Device::Cpu)
}

fn close(x: &Tensor, expected: f64) -> Result<()> {
    let actual = x.to_scalar::<f64>()?;
    assert!((actual - expected).abs() < 1e-11, "{actual} != {expected}");
    Ok(())
}

// Override the square's derivative with 3x² to catch accidental fallback.
struct Rule;
impl CustomJvp for Rule {
    fn forward(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(vec![inputs[0].square()?])
    }
    fn jvp(&self, p: &[Tensor], d: &[Tensor]) -> Result<Vec<Tensor>> {
        Ok(vec![p[0].square()?.mul_scalar(3f64)?.mul(&d[0])?])
    }
}

impl CustomVjp for Rule {
    type Saved = Tensor;
    fn forward(&self, inputs: &[Tensor]) -> Result<(Vec<Tensor>, Self::Saved)> {
        let square = inputs[0].square()?;
        let slope = square.mul_scalar(3f64)?;
        Ok((vec![square], slope))
    }
    fn backward(&self, slope: &Tensor, seeds: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(slope.mul(&seeds[0])?)])
    }
    fn supports_higher_order(&self) -> bool {
        true
    }
}

#[test]
fn custom_rules_keep_projected_inputs_inside_checkpoint() -> Result<()> {
    let x = scalar(2.)?;
    let key = RandomKey::new(37);
    let scale = key
        .uniform((), DType::F64, &Device::Cpu)?
        .to_scalar::<f64>()?;
    let compiled = make_ir(
        |a| Ok(vec![a[0].mul(&a[0].random_uniform(key)?)?]),
        &[TensorSpec::of(&x)],
    )?
    .compile()?;
    for reverse in [false, true] {
        let f = |t: &Tensor| {
            let compiled = compiled.clone();
            checkpoint(
                move |v| {
                    let p = std::slice::from_ref(v);
                    let square = if reverse {
                        custom_vjp(Rule, p)?
                    } else {
                        custom_jvp(Rule, p)?
                    };
                    Ok(compiled.run(&square)?.remove(0))
                },
                t,
            )
        };
        let (y, dy) = jvp(f, &x, &scalar(-2.)?)?;
        close(&y, 4. * scale)?;
        close(&dy, -24. * scale)?;
        close(&grad(f)(&x)?, 12. * scale)?;
        close(&grad(grad(f))(&x)?, 12. * scale)?;
        close(&grad(grad(grad(f)))(&x)?, 6. * scale)?;
    }
    Ok(())
}

#[test]
fn nested_checkpoint_recomputes_scan_releasing_intermediates() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    let xs = Tensor::from_slice(&[1f64, -2., 3.], 3, &Device::Cpu)?;
    let count = Arc::new(AtomicUsize::new(0));
    let counter = count.clone();
    let block = move |a: &Tensor| {
        let (c, ys) = scan(
            |carry, t| {
                counter.fetch_add(1, Relaxed);
                let z = carry.add(t)?;
                Ok((z.clone(), z.square()?.mul(&z)?))
            },
            a,
            &xs,
        )?;
        c.add(&ys.sum_all()?)
    };
    let plain = block(&x)?;
    let bytes = |y: &Tensor| -> Result<usize> {
        Ok(y.graph()?.nodes().iter().map(|n| n.snapshot_bytes).sum())
    };
    let plain_bytes = bytes(&plain)?;
    count.store(0, Relaxed);
    let y = checkpoint(move |t| checkpoint(block.clone(), t), &x)?;
    assert_eq!(bytes(&y)?, 8);
    assert!(plain_bytes > 8);
    assert_eq!(count.load(Relaxed), 3);
    for passes in 1..=2 {
        // Each traversal replays the outer and then the inner region.
        close(y.gradients()?.get(&x).unwrap(), 79.)?;
        assert_eq!(count.load(Relaxed), 3 + 6 * passes);
    }
    Ok(())
}

#[test]
fn parallel_replay_error_rolls_back_and_releases_custom_callback() -> Result<()> {
    let x = scalar(2.)?.require_grad()?;
    x.square()?.backward()?;
    let old = x.grad()?.unwrap();
    let marker = Arc::new(AtomicUsize::new(0));
    let weak = Arc::downgrade(&marker);
    let bad = checkpoint(
        move |t| {
            if marker.fetch_add(1, Relaxed) == 1 {
                return Err(Error::StorageOutOfBounds);
            }
            Ok(custom_vjp(Rule, std::slice::from_ref(t))?.remove(0))
        },
        &x,
    )?;
    let roots = [bad, checkpoint(|t| t.square(), &x)?];
    let bytes = graph(&roots)?
        .nodes()
        .iter()
        .map(|n| n.snapshot_bytes)
        .sum::<usize>();
    assert_eq!(bytes, 16);
    let run = || {
        parallel_backward(
            ParallelOptions {
                workers: 2,
                deterministic: true,
            },
            || backward_many(&roots, &[]),
        )
    };
    assert!(matches!(run(), Err(Error::StorageOutOfBounds)));
    assert!(is_grad_enabled());
    assert_eq!(x.grad()?.unwrap().id(), old.id());
    run()?;
    close(&x.grad()?.unwrap(), 20.)?;
    assert_eq!(weak.upgrade().unwrap().load(Relaxed), 3);
    drop(roots);
    assert!(weak.upgrade().is_none());
    Ok(())
}

// Even an intermediate built from the same outer leaf is not an explicit
// checkpoint operand. This callback only attempts the capture on replay.
struct Hidden(Tensor);

impl CustomVjp for Hidden {
    type Saved = Tensor;
    fn forward(&self, inputs: &[Tensor]) -> Result<(Vec<Tensor>, Tensor)> {
        let x = &inputs[0];
        let slope = if x.requires_grad() {
            x.mul(&self.0)?
        } else {
            x.square()?
        };
        Ok((vec![x.square()?], slope))
    }
    fn backward(&self, slope: &Tensor, seeds: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(slope.mul(&seeds[0])?)])
    }
    fn supports_higher_order(&self) -> bool {
        true
    }
}

#[test]
fn previously_computed_parent_value_is_not_a_local_projection() -> Result<()> {
    let x = scalar(2.)?;
    let outer = |a: &Tensor| {
        let hidden = a.square()?;
        grad(|t| {
            let captured = hidden.clone();
            checkpoint(
                move |v| {
                    Ok(custom_vjp(Hidden(captured.clone()), std::slice::from_ref(v))?.remove(0))
                },
                t,
            )
        })(a)
    };
    assert!(
        matches!(grad(outer)(&x),Err(Error::Autograd(e)) if e.op=="checkpoint" && e.reason.contains("captured tracked"))
    );
    close(&grad(grad(|t| checkpoint(Tensor::square, t)))(&x)?, 2.)
}
