#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{
        AutogradErrorKind, ParallelGuard, ParallelOptions, backward_many, backward_many_retain,
        detect_anomaly, graph,
    },
};
use std::sync::{Arc, Mutex};

fn scalar(value: f64) -> Result<Tensor> {
    Tensor::full(value, (), &Device::Cpu)
}

fn values(t: &Tensor) -> Result<Vec<f64>> {
    t.to_dtype(DType::F64)?.to_vec::<f64>()
}

#[test]
fn leaf_hook_rejects_one_reduced_delta_before_publication() -> Result<()> {
    for (workers, deterministic) in [(1, true), (4, true), (4, false)] {
        let _scope = ParallelGuard::new(ParallelOptions {
            workers,
            deterministic,
        })?;
        for dtype in [DType::F32, DType::F64] {
            let x = Tensor::from_vec(vec![1f64, 2.], 2, &Device::Cpu)?
                .to_dtype(dtype)?
                .require_grad()?;
            let b = scalar(3.)?.to_dtype(dtype)?.require_grad()?;
            x.sum_all()?.add(&b)?.backward()?;
            let old_x = x.grad()?.unwrap();
            let old_b = b.grad()?.unwrap();
            let z = x.mul(&x)?.broadcast_add(&b)?;
            z.retain_grad()?;
            let left = z.mul(&x)?.sum_all()?;
            let right = z.mul(&z)?.sum_all()?;
            let roots = [left.clone(), right, left];
            let seeds = [2., -1., 1.]
                .into_iter()
                .map(|k| scalar(k)?.to_dtype(dtype).map(Some))
                .collect::<Result<Vec<_>>>()?;
            // Each square retains a single input. z*x retains both.
            let bytes = graph(&roots)?
                .nodes()
                .iter()
                .map(|node| node.snapshot_bytes)
                .sum::<usize>();
            assert_eq!(bytes, 8 * dtype.size_in_bytes());

            let observed = Arc::new(Mutex::new(Vec::new()));
            let seen = observed.clone();
            let hook = x.register_hook(move |delta| {
                seen.lock().unwrap().push(values(delta)?);
                Err(Error::StorageOutOfBounds)
            })?;
            assert!(matches!(
                backward_many(&roots, &seeds),
                Err(Error::StorageOutOfBounds)
            ));
            assert!(hook.remove()?);
            // L = 3 sum(z*x) - sum(z*z), dz = 3x - 2z, dx = 3z + 2x*dz.
            assert_eq!(observed.lock().unwrap().as_slice(), &[vec![2., -11.]]);
            assert_eq!(x.grad()?.unwrap().id(), old_x.id());
            assert_eq!(b.grad()?.unwrap().id(), old_b.id());
            assert!(z.grad()?.is_none());

            for n in [1., 2.] {
                if n == 1. {
                    backward_many_retain(&roots, &seeds)?;
                } else {
                    backward_many(&roots, &seeds)?;
                }
                assert_eq!(values(&x.grad()?.unwrap())?, [1. + 2. * n, 1. - 11. * n]);
                assert_eq!(values(&b.grad()?.unwrap())?, [1. - 13. * n]);
                assert_eq!(values(&z.grad()?.unwrap())?, [-5. * n, -8. * n]);
            }
            for t in [&x, &b, &z] {
                t.zero_grad()?;
                assert!(t.grad()?.is_none());
            }
            for root in &roots[..2] {
                assert!(
                    matches!(root.backward(), Err(Error::Autograd(e)) if e.kind == AutogradErrorKind::Consumed)
                );
            }
            assert_eq!(values(&old_x)?, [1., 1.]);
            assert_eq!(values(&old_b)?, [1.]);
            x.mul(&x)?.broadcast_add(&b)?.sum_all()?.backward()?;
            assert_eq!(values(&x.grad()?.unwrap())?, [2., 4.]);
            assert_eq!(values(&b.grad()?.unwrap())?, [2.]);
            assert!(z.grad()?.is_none());
        }
    }
    Ok(())
}

#[test]
fn final_persistent_add_overflow_rolls_back_and_releases_roots() -> Result<()> {
    for workers in [1, 4] {
        let _scope = ParallelGuard::new(ParallelOptions {
            workers,
            deterministic: true,
        })?;
        let a = scalar(1.)?.require_grad()?;
        let b = scalar(2.)?.require_grad()?;
        let c = scalar(3.)?.require_grad()?;
        a.square()?.backward()?;
        c.backward_with(&scalar(f64::MAX)?)?;
        let old_a = a.grad()?.unwrap();
        let old_c = c.grad()?.unwrap();
        // All local contributions and their reductions are finite. Only
        // adding the final leaf's delta to its old slot overflows.
        let roots = [a.add(&b)?, c.add(&c)?];
        let seeds = [Some(scalar(1.)?), Some(scalar(f64::MAX / 2.)?)];
        let failure = detect_anomaly(|| backward_many(&roots, &seeds));
        assert!(
            matches!(failure, Err(Error::Autograd(e)) if e.kind == AutogradErrorKind::Anomaly && e.reason.contains("persistent accumulation"))
        );
        assert_eq!(a.grad()?.unwrap().id(), old_a.id());
        assert!(b.grad()?.is_none());
        assert_eq!(c.grad()?.unwrap().id(), old_c.id());
        c.zero_grad()?;
        detect_anomaly(|| backward_many(&roots, &seeds))?;
        assert_eq!(values(&a.grad()?.unwrap())?, [3.]);
        assert_eq!(values(&b.grad()?.unwrap())?, [1.]);
        assert_eq!(values(&c.grad()?.unwrap())?, [f64::MAX]);
        assert_eq!(values(&old_a)?, [2.]);
        assert_eq!(values(&old_c)?, [f64::MAX]);
    }
    Ok(())
}
