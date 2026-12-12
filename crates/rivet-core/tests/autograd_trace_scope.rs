#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, grad, is_grad_enabled, no_grad, vjp},
};
use std::panic::{AssertUnwindSafe, catch_unwind};

fn rejected<T>(result: Result<T>) {
    assert!(matches!(
        result,
        Err(Error::Autograd(e)) if e.kind == AutogradErrorKind::HigherOrderUnsupported
    ));
}

#[test]
fn unwind_closes_only_the_child_and_siblings_cannot_reuse_it() -> Result<()> {
    let x = Tensor::full(3f64, (), &Device::Cpu)?;
    let derivative = grad(|outer| {
        let parent = outer.graph()?.nodes()[0].layer;
        assert_ne!(parent, 0);
        let mut escaped = None;
        let panic = catch_unwind(AssertUnwindSafe(|| {
            let _ = vjp(
                |child| -> Result<Tensor> {
                    escaped = Some(child.clone());
                    no_grad(|| panic!("interrupted trace"))
                },
                outer,
            );
        }));
        assert!(panic.is_err());
        assert!(is_grad_enabled());
        let old = escaped.unwrap();
        let prior = old.graph()?;
        let previous = &prior.nodes()[0];
        assert_eq!(previous.parent_layer, parent);
        rejected(vjp(
            |sibling| {
                let current = sibling.graph()?;
                assert_eq!(current.nodes()[0].parent_layer, parent);
                assert_ne!(current.nodes()[0].layer, previous.layer);
                Ok(old.clone())
            },
            outer,
        ));
        rejected(vjp(Tensor::square, &old));
        // An ancestor capture is valid. For d/dz (z * outer) the returned
        // derivative must retain exactly the outer dependency.
        let captured = grad(|z| z.mul(outer))(outer)?;
        captured.add(&outer.square()?)
    });
    no_grad(|| -> Result<()> {
        assert_eq!(derivative(&x)?.to_scalar::<f64>()?, 7.);
        assert!(!is_grad_enabled());
        Ok(())
    })?;
    assert!(is_grad_enabled());
    assert_eq!(grad(Tensor::square)(&x)?.to_scalar::<f64>()?, 6.);
    Ok(())
}

#[test]
fn failed_reverse_reentry_keeps_the_guard_live_until_return() -> Result<()> {
    let x = Tensor::full(3f64, (), &Device::Cpu)?.require_grad()?;
    let y = x.square()?;
    let hook = x.register_hook(|g| {
        rejected(grad(Tensor::square)(g));
        rejected(g.detach().require_grad()?.backward());
        grad(Tensor::square)(g).map(Some)
    })?;
    rejected(y.backward());
    assert!(x.grad()?.is_none());
    assert!(hook.remove()?);
    assert_eq!(grad(Tensor::square)(&x)?.to_scalar::<f64>()?, 6.);
    y.backward()?;
    assert_eq!(x.grad()?.unwrap().to_scalar::<f64>()?, 6.);
    Ok(())
}

mod allocation {
    use super::*;
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
    };

    // Scope the probe to this thread so parallel tests cannot perturb it.
    thread_local! {
        static CALLS: Cell<Option<usize>> = const { Cell::new(None) };
    }
    struct Counter;
    #[global_allocator]
    static COUNTER: Counter = Counter;

    // SAFETY: the counter uses constant-initialized, destructor-free TLS and
    // forwards the original pointer and layout unchanged to System.
    unsafe impl GlobalAlloc for Counter {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if let Some(count) = CALLS.get() {
                CALLS.set(Some(count.wrapping_add(1)));
            }
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    fn measure<T>(f: impl Fn() -> Result<T>) -> Result<usize> {
        drop(f()?);
        let _restore = std::mem::DropGuard::new(CALLS.replace(Some(0)), |old| CALLS.set(old));
        std::hint::black_box(f()?);
        Ok(CALLS.get().unwrap())
    }

    #[test]
    fn disabled_tracking_allocates_only_the_ordinary_primal() -> Result<()> {
        let x = Tensor::full(3f64, [2, 2], &Device::Cpu)?.require_grad()?;
        let plain = x.detach();
        let coeff = Tensor::full(2f64, [2, 2], &Device::Cpu)?;
        let ordinary = measure(|| plain.mul(&coeff))?;
        let disabled = measure(|| no_grad(|| x.mul(&coeff)))?;
        let recorded = measure(|| x.mul(&coeff))?;
        eprintln!("mul allocations: ordinary={ordinary}, no_grad={disabled}, recorded={recorded}");
        assert_eq!(ordinary, disabled);
        assert!(recorded > disabled);
        // Entering the recording guard alone requires no allocation. A
        // detached alias still owns ordinary tensor and layout metadata.
        assert_eq!(measure(|| no_grad(|| Ok(&x)))?, 0);
        assert_eq!(
            measure(|| no_grad(|| Ok(x.detach())))?,
            measure(|| Ok(plain.detach()))?
        );
        let result = no_grad(|| x.mul(&coeff))?;
        assert!(!result.requires_grad() && coeff.is_uniquely_owned());
        Ok(())
    }
}
