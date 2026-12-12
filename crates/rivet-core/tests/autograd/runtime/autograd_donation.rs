#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{CompiledProgram, TensorSpec, grad, make_ir, vjp},
};

const CPU: Device = Device::Cpu;

fn square(x: &Tensor) -> Result<CompiledProgram> {
    make_ir(|a| Ok(vec![a[0].square()?]), &[TensorSpec::of(x)])?.compile()
}

fn vector() -> Result<Tensor> {
    Tensor::from_slice(&[2f64, 3., 4.], 3, &CPU)
}

#[test]
fn exact_pointer_reuse_with_repeated_reads_and_nonzero_donor_slot() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::arange(1f64, 130., &CPU)?.to_dtype(dtype)?;
        let bias = Tensor::ones((), dtype, &CPU)?;
        let coefficient = Tensor::ones(129, dtype, &CPU)?;
        let p = make_ir(
            |a| {
                let weights = a[1].constant(&coefficient)?;
                Ok(vec![a[1].square()?.add(&a[0])?.add(&weights)?])
            },
            &[TensorSpec::of(&bias), TensorSpec::of(&x)],
        )?
        .compile()?;
        let expected = p.run(&[bias.clone(), x.clone()])?;
        let address = x.cpu_view()?.base;
        let old = x.weak_storage();
        let (ys, reused) = p.run_donated(vec![bias, x], 1)?;
        assert!(reused);
        assert_eq!(ys[0].cpu_view()?.base, address);
        assert!(old.upgrade().is_none());
        assert!(ys[0].all_close(&expected[0], 0., 0., false)?);
    }
    Ok(())
}

#[test]
fn aliases_views_saved_values_and_concurrent_readers_keep_old_data() -> Result<()> {
    let x = vector()?;
    let p = square(&x)?;
    let alias = x.clone();
    let (y, reused) = p.run_donated(vec![x], 0)?;
    assert!(!reused && !alias.same_storage(&y[0]));
    assert_eq!(alias.to_vec1::<f64>()?, [2., 3., 4.]);
    let sub = Tensor::ones(5, DType::F64, &CPU)?.narrow(0, 1, 3)?;
    assert!(!p.run_donated(vec![sub], 0)?.1);
    let strided = Tensor::ones([3, 3], DType::F64, &CPU)?.t()?;
    assert!(!square(&strided)?.run_donated(vec![strided], 0)?.1);
    let factor = vector()?;
    let (_, pull) = vjp(|t| t.mul(&factor), &alias)?;
    let (y, reused) = p.run_donated(vec![factor], 0)?;
    assert!(!reused);
    assert_eq!(y[0].to_vec1::<f64>()?, [4., 9., 16.]);
    assert_eq!(
        pull.apply(&alias.ones_like()?)?.to_vec1::<f64>()?,
        [2., 3., 4.]
    );
    // Completion of a CPU read can be delayed past a donation attempt.
    let x = vector()?;
    let reader = x.clone();
    std::thread::scope(|scope| -> Result<()> {
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let ready = barrier.clone();
        let task = scope.spawn(move || {
            ready.wait();
            reader.to_vec1::<f64>()
        });
        let result = p.run_donated(vec![x], 0);
        barrier.wait();
        assert!(!result?.1);
        assert_eq!(task.join().unwrap()?, [2., 3., 4.]);
        Ok(())
    })
}

#[test]
fn fallback_preserves_derivatives_and_rejects_unsafe_schedules() -> Result<()> {
    let x = vector()?.require_grad()?;
    let p = square(&x)?;
    let weak = x.weak_storage();
    let (result, donated) = p.run_donated(vec![x], 0)?;
    assert!(!donated && result[0].requires_grad());
    result[0].sum_all()?.backward()?;
    drop(result);
    assert!(weak.upgrade().is_none());
    let dx = grad(|t| {
        assert!(!p.run_donated(vec![vector()?], 0)?.1);
        let (y, reused) = p.run_donated(vec![t.clone()], 0)?;
        assert!(!reused);
        y[0].sum_all()
    })(&vector()?)?;
    assert_eq!(dx.to_vec1::<f64>()?, [4., 6., 8.]);
    let x = vector()?;
    let spec = TensorSpec::of(&x);
    for program in [
        make_ir(|a| Ok(a.to_vec()), std::slice::from_ref(&spec))?,
        make_ir(
            |a| Ok(vec![a[0].square()?, a[0].neg()?]),
            std::slice::from_ref(&spec),
        )?,
        make_ir(|a| Ok(vec![a[0].sum_all()?]), std::slice::from_ref(&spec))?,
    ] {
        let compiled = program.compile()?;
        let (out, reused) = compiled.run_donated(vec![vector()?], 0)?;
        assert!(!reused);
        for (a, b) in out.iter().zip(program.run(std::slice::from_ref(&x))?) {
            assert!(a.all_close(&b, 0., 0., false)?);
        }
    }
    let m = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 2], &CPU)?;
    let transpose =
        make_ir(|a| Ok(vec![a[0].permute(&[1, 0])?]), &[TensorSpec::of(&m)])?.compile()?;
    let (value, reused) = transpose.run_donated(vec![m], 0)?;
    assert!(!reused);
    assert_eq!(value[0].to_vec::<f64>()?, [1., 3., 2., 4.]);
    assert!(p.run_donated(vec![x], 1).is_err());
    Ok(())
}
