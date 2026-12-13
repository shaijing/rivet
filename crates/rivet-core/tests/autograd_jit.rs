#![cfg(target_os = "linux")]
use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{TensorSpec, grad, jit, jit_with_static, make_ir, tracing_ir},
};
use std::sync::atomic::{AtomicUsize, Ordering};
const CPU: Device = Device::Cpu;
fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}

#[test]
fn specialization_is_single_flight_and_retriable() -> Result<()> {
    let calls = AtomicUsize::new(0);
    let model = jit(|xs| {
        assert!(tracing_ir());
        if calls.fetch_add(1, Ordering::Relaxed) == 0 {
            return Err(rivet_core::Error::InvalidArgument {
                op: "sample",
                reason: "failed trace",
            });
        }
        Ok(vec![xs[0].powf(3.)?])
    });
    assert!(model.run(&[scalar(1.)?]).is_err());
    assert!(!tracing_ir());
    assert_eq!(model.cache_size(), 0);
    std::thread::scope(|scope| {
        let jobs = (0..8)
            .map(|i| {
                let model = &model;
                scope.spawn(move || -> Result<()> {
                    let v = i as f64;
                    assert_eq!(model.run(&[scalar(v)?])?[0].to_scalar::<f64>()?, v.powi(3));
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        for job in jobs {
            job.join().unwrap()?;
        }
        Ok::<_, rivet_core::Error>(())
    })?;
    let x = scalar(2.)?;
    let run = |t: &Tensor| Ok(model.run(std::slice::from_ref(t))?.remove(0));
    assert_eq!(grad(grad(run))(&x)?.to_scalar::<f64>()?, 12.);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(model.cache_size(), 1);
    let ready = model.lower(&[TensorSpec::of(&x)])?;
    model.clear_cache();
    assert_eq!(model.cache_size(), 0);
    assert_eq!(ready.run(&[x])?[0].to_scalar::<f64>()?, 8.);
    Ok(())
}

#[test]
fn shape_dtype_and_static_keys_and_composed_gradient() -> Result<()> {
    let model = jit_with_static(|xs, mean: &bool| {
        let y = xs[0].square()?;
        Ok(vec![if *mean { y.mean_all()? } else { y.sum_all()? }])
    });
    let x = Tensor::from_slice(&[2f64, 3.], 2, &CPU)?;
    assert_eq!(
        model.run(std::slice::from_ref(&x), &true)?[0].to_scalar::<f64>()?,
        6.5
    );
    assert_eq!(
        model.run(std::slice::from_ref(&x), &false)?[0].to_scalar::<f64>()?,
        13.
    );
    model.lower(&[TensorSpec::new(2, DType::F32, CPU)?], &false)?;
    model.lower(&[TensorSpec::of(&scalar(1.)?)], &false)?;
    assert_eq!(model.cache_size(), 4);
    let p = make_ir(
        |xs| {
            let u = xs[0].reshape([2])?;
            let y = u.powf(3.)?.mul(&xs[0])?.sum_all()?;
            let du = y.grad_wrt(std::slice::from_ref(&u))?.remove(0);
            Ok(vec![du.sum_all()?.grad_wrt(xs)?.remove(0)])
        },
        &[TensorSpec::of(&x)],
    )?;
    // Treating u as independent gives 3u²x; the outer derivative sees u=x.
    assert_eq!(p.compile()?.run(&[x])?[0].to_vec::<f64>()?, [36., 81.]);
    Ok(())
}

#[test]
fn frozen_specializations_are_structural_versioned_and_retriable() -> Result<()> {
    use rivet_core::ir::{
        BackendExecutable, BackendRegistry, BackendTarget, CompilerBackend, FrozenProgram,
    };
    use std::sync::Arc;
    #[derive(Default)]
    struct Compiler {
        calls: AtomicUsize,
        version: AtomicUsize,
    }
    impl CompilerBackend for Compiler {
        fn version(&self) -> u64 {
            self.version.load(Ordering::SeqCst) as u64
        }
        fn check(&self, _: &FrozenProgram, _: &BackendTarget) -> Result<()> {
            Ok(())
        }
        fn compile(&self, p: &FrozenProgram, _: &BackendTarget) -> Result<BackendExecutable> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(rivet_core::Error::Compilation("retry".into()));
            }
            Ok(BackendExecutable::Native(p.compile()?))
        }
    }
    let compiler = Arc::new(Compiler::default());
    let mut registry = BackendRegistry::new(2);
    registry.register("counted", compiler.clone())?;
    let cpu = BackendTarget::Cpu;
    let build = |c: f64| {
        make_ir(
            |x| Ok(vec![x[0].add(&x[0].constant(&scalar(c)?)?)?]),
            &[TensorSpec::of(&scalar(0.)?)],
        )?
        .freeze(false)
    };
    let a = build(1.)?;
    let b = build(1.)?;
    assert_eq!(a.fingerprint()?, b.fingerprint()?);
    assert_ne!(a.fingerprint()?, build(2.)?.fingerprint()?);
    assert!(a.pliron_ir()?.contains("rivet.add"));
    assert!(registry.compile("counted", &a, &cpu).is_err());
    assert_eq!(registry.cache_size(), 0);
    std::thread::scope(|scope| -> Result<()> {
        let calls = (0..8)
            .map(|i| {
                let p = if i % 2 == 0 { &a } else { &b };
                let registry = &registry;
                scope.spawn(move || registry.compile("counted", p, &BackendTarget::Cpu))
            })
            .collect::<Vec<_>>();
        for call in calls {
            let BackendExecutable::Native(f) = call.join().expect("worker")? else {
                panic!()
            };
            assert_eq!(f.run(&[scalar(2.)?])?[0].to_scalar::<f64>()?, 3.);
        }
        Ok(())
    })?;
    assert_eq!(compiler.calls.load(Ordering::SeqCst), 2);
    compiler.version.store(1, Ordering::SeqCst);
    registry.compile("counted", &a, &cpu)?;
    registry.compile("counted", &build(2.)?, &cpu)?;
    assert_eq!(compiler.calls.load(Ordering::SeqCst), 4);
    assert_eq!(registry.cache_size(), 2);
    Ok(())
}
