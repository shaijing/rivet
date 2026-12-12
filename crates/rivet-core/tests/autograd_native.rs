#![cfg(all(feature = "autograd", target_os = "linux"))]

use rivet_core::{
    DType, Device, Result, Shape, Tensor,
    autograd::{Program, TensorSpec, grad, jvp, make_ir, no_grad, vjp},
};
use std::{fs, process::Command, sync::Barrier};

const CPU: Device = Device::Cpu;

fn spec(shape: impl Into<Shape>) -> Result<TensorSpec> {
    TensorSpec::new(shape, DType::F64, CPU)
}

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}

fn sequence(shape: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
    let shape = shape.into();
    if shape.elem_count() == 0 {
        return Tensor::zeros(shape, dtype, &CPU);
    }
    Tensor::arange(1f64, 1. + shape.elem_count() as f64, &CPU)?
        .affine(0.03125, 0.25)?
        .reshape(shape)?
        .to_dtype(dtype)
}

fn compare(p: &Program, args: &[Tensor]) -> Result<Vec<Tensor>> {
    let expected = p.run(args)?;
    let actual = p.compile()?.run(args)?;
    assert_eq!(actual.len(), expected.len());
    for (index, (result, target)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(
            TensorSpec::of(result),
            TensorSpec::of(target),
            "output {index}"
        );
        let (rtol, atol) = match result.dtype() {
            DType::F32 => (3e-6, 2e-7),
            DType::F64 => (2e-13, 1e-14),
            other => panic!("unexpected compiled dtype {other:?}"),
        };
        assert!(
            result.all_close(target, rtol, atol, false)?,
            "output {index}: {:?} != {:?}",
            result.to_dtype(DType::F64)?.to_vec::<f64>()?,
            target.to_dtype(DType::F64)?.to_vec::<f64>()?
        );
    }
    Ok(actual)
}

#[test]
fn broadcast_arithmetic_and_transcendentals_with_strided_residuals() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = sequence([4, 5], dtype)?.narrow(1, 1, 3)?.t()?;
        let b = sequence([4, 1], dtype)?.t()?;
        let c = sequence([3, 3], dtype)?.narrow(1, 1, 1)?;
        let p = make_ir(
            |args| {
                let a = &args[0];
                let b = &args[1];
                let offset = a.constant(&c)?;
                let z = a.mul(b)?.add(&offset)?.div(&a.scalar(2.)?)?;
                Ok(vec![
                    a.clone(),
                    offset,
                    z.sub(b)?,
                    z.pow(b)?,
                    z.powf(2.25)?,
                    z.sin()?,
                    z.cos()?,
                    z.exp()?,
                    z.log()?,
                    z.sqrt()?,
                    z.tanh()?,
                    z.sigmoid()?,
                    z.neg()?,
                    z.stop_gradient()?,
                    z.clone(),
                    z,
                ])
            },
            &[TensorSpec::of(&x), TensorSpec::of(&b)],
        )?;
        drop(c);
        let values = compare(&p, &[x, b])?;
        assert_eq!(values[2].dims(), [3, 4]);
        assert_eq!(values[1].dims(), [3, 1]);
    }
    Ok(())
}

#[test]
fn views_reductions_and_shared_intermediates() -> Result<()> {
    let a = sequence([3, 4, 2], DType::F64)?.permute(&[2, 0, 1])?;
    let b = scalar(-0.75)?.broadcast_as([1, 3, 1])?;
    let f = make_ir(
        |p| {
            let grid = p[0]
                .add(&p[1].broadcast_as([2, 3, 4])?)?
                .permute(&[1, 2, 0])?;
            let flat = grid.reshape([4, 6])?;
            let avg = grid.mean(&[2, 0], true)?;
            Ok(vec![
                grid.sum(&[1], false)?,
                avg.clone(),
                grid.sub(&avg)?,
                flat.mean(&[0], false)?,
                flat.sum(&[], true)?,
                grid.sum_all()?,
                grid.mean_all()?,
                grid.sum(&[2, 0], true)?,
                p[1].clone(),
            ])
        },
        &[TensorSpec::of(&a), TensorSpec::of(&b)],
    )?;
    compare(&f, &[a, b])?;
    Ok(())
}

#[test]
fn empty_axes_and_fully_specialized_programs() -> Result<()> {
    let empty = Tensor::zeros([2, 0, 3], DType::F64, &CPU)?;
    let f = make_ir(
        |p| {
            Ok(vec![
                p[0].exp()?,
                p[0].sum(&[1], false)?,
                p[0].sum_all()?,
                p[0].permute(&[2, 1, 0])?.reshape([0, 6])?,
                p[1].broadcast_as([2, 0, 3])?,
            ])
        },
        &[TensorSpec::of(&empty), spec(())?],
    )?;
    let values = compare(&f, &[empty, scalar(3.)?])?;
    assert_eq!(values[1].to_vec::<f64>()?, [0.; 6]);
    assert_eq!(values[2].to_scalar::<f64>()?, 0.);
    let p = make_ir(|a| Ok(vec![a[0].square()?, a[0].clone()]), &[spec(())?])?;
    let constants = p.specialize(&[Some(scalar(3.)?)])?;
    let outputs = compare(&constants, &[])?;
    assert_eq!(outputs[0].to_scalar::<f64>()?, 9.);
    assert_eq!(outputs[1].to_scalar::<f64>()?, 3.);
    let no_outputs = make_ir(|_| Ok(vec![]), &[spec(())?])?;
    assert!(compare(&no_outputs, &[scalar(1.)?])?.is_empty());
    Ok(())
}

#[test]
fn vector_matrix_and_broadcast_batch_contractions() -> Result<()> {
    for (a, b) in [
        (vec![3], vec![3]),
        (vec![2, 3], vec![3]),
        (vec![3], vec![3, 4]),
        (vec![3], vec![2, 1, 3, 5]),
        (vec![2, 1, 4, 3], vec![3]),
        (vec![2, 1, 4, 3], vec![5, 3, 2]),
        (vec![2, 1, 3, 4], vec![1, 5, 4, 8]),
        (vec![0, 4, 3], vec![1, 3, 2]),
        (vec![2, 0], vec![0, 3]),
    ] {
        let args = [sequence(a, DType::F64)?, sequence(b, DType::F64)?];
        let f = make_ir(
            |p| Ok(vec![p[0].matmul(&p[1])?]),
            &args.each_ref().map(TensorSpec::of),
        )?;
        compare(&f, &args)?;
    }
    let args = [
        sequence([2, 3, 4], DType::F32)?.t()?,
        sequence([2, 3], DType::F32)?.t()?,
    ];
    let f = make_ir(
        |p| Ok(vec![p[0].matmul(&p[1])?.square()?.sum_all()?]),
        &args.each_ref().map(TensorSpec::of),
    )?;
    compare(&f, &args)?;
    compare(&f.grad()?, &args)?;
    Ok(())
}

#[test]
fn native_ad_programs_and_eager_nesting_obey_stops() -> Result<()> {
    // f = x^4 + x stop(x); at 2 the value and first three derivatives
    // are 20, 34, 48, 48.
    let f = make_ir(
        |p| {
            let x = &p[0];
            Ok(vec![x.powf(4.)?.add(&x.mul(&x.stop_gradient()?)?)?])
        },
        &[spec(())?],
    )?;
    let x = scalar(2.)?;
    let mut derivative = f.clone();
    for target in [34., 48., 48.] {
        derivative = derivative.grad()?;
        let y = compare(&derivative, std::slice::from_ref(&x))?;
        assert_eq!(y[0].to_scalar::<f64>()?, target);
    }
    let d = scalar(0.5)?;
    let result = compare(&f.jvp()?, &[x.clone(), d.clone()])?;
    assert_eq!(result[0].to_scalar::<f64>()?, 20.);
    assert_eq!(result[1].to_scalar::<f64>()?, 17.);
    let pulled = compare(&f.vjp()?, &[x.clone(), scalar(-3.)?])?;
    assert_eq!(pulled[0].to_scalar::<f64>()?, -102.);
    let mixed = compare(
        &f.grad()?.jvp()?.vjp()?,
        &[x.clone(), d.clone(), scalar(3.)?, scalar(-1.)?],
    )?;
    assert_eq!(mixed[0].to_scalar::<f64>()?, 120.);
    assert_eq!(mixed[1].to_scalar::<f64>()?, -48.);

    let native = f.compile()?;
    let run = |t: &Tensor| Ok(native.run(std::slice::from_ref(t))?.remove(0));
    assert_eq!(grad(grad(grad(run)))(&x)?.to_scalar::<f64>()?, 48.);
    assert_eq!(jvp(run, &x, &d)?.1.to_scalar::<f64>()?, 17.);
    assert_eq!(vjp(run, &x)?.1.apply(&d)?.to_scalar::<f64>()?, 17.);
    let leaf = x.require_grad()?;
    assert!(!no_grad(|| run(&leaf))?.requires_grad());
    run(&leaf)?.backward()?;
    assert_eq!(leaf.grad()?.unwrap().to_scalar::<f64>()?, 34.);
    Ok(())
}

#[test]
fn one_loop_for_a_chain_and_validation_before_dispatch() -> Result<()> {
    let f = make_ir(
        |p| Ok(vec![p[0].sin()?.cos()?.exp()?.tanh()?.neg()?]),
        &[spec(257)?],
    )?;
    let native = f.compile()?;
    assert_eq!(native.loop_count(), 1);
    let x = sequence(257, DType::F64)?;
    assert!(native.run(&[]).is_err());
    assert!(native.run(&[x.clone(), x.clone()]).is_err());
    assert!(native.run(&[scalar(1.)?]).is_err());
    assert!(native.run(&[x.to_dtype(DType::F32)?]).is_err());
    let y = native.run(&[x])?;
    for (i, v) in y[0].to_vec::<f64>()?.into_iter().enumerate() {
        let t = 0.25 + (i + 1) as f64 / 32.;
        assert!((v + t.sin().cos().exp().tanh()).abs() < 2e-13);
    }
    Ok(())
}

#[test]
fn concurrent_calls_own_their_outputs_and_scratch() -> Result<()> {
    let p = make_ir(
        |p| {
            let m = p[0].square()?.mean(&[1], true)?;
            let z = p[0].add(&m)?;
            // z is shared by several stages, but is not an output. It must
            // remain live until the last reduction consumes it.
            Ok(vec![
                z.sum_all()?,
                z.sum(&[0], false)?,
                z.mean(&[1], false)?,
            ])
        },
        &[spec([128, 64])?],
    )?;
    let compiled = p.compile()?;
    drop(p);
    assert!(compiled.scratch_bytes() > 0);
    let barrier = Barrier::new(8);
    std::thread::scope(|scope| {
        let workers = (1..=8)
            .map(|i| {
                let compiled = &compiled;
                let barrier = &barrier;
                scope.spawn(move || -> Result<()> {
                    let k = f64::from(i);
                    let x = Tensor::full(k, [128, 64], &CPU)?;
                    barrier.wait();
                    let first = compiled.run(std::slice::from_ref(&x))?;
                    for _ in 0..12 {
                        let y = compiled.run(std::slice::from_ref(&x))?;
                        assert_eq!(y[0].to_scalar::<f64>()?, 8192. * (k + k * k));
                    }
                    assert_eq!(first[1].to_vec::<f64>()?, [128. * (k + k * k); 64]);
                    assert_eq!(first[2].to_vec::<f64>()?, [k + k * k; 128]);
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            worker.join().unwrap()?;
        }
        Ok(())
    })
}

#[test]
fn exported_object_links_and_runs_without_rivet()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let coefficients = sequence(3, DType::F64)?;
    let f = make_ir(
        |p| {
            let c = p[0].constant(&coefficients)?;
            let z = p[0].add(&c)?.square()?;
            Ok(vec![z.add(&p[0])?, z.sum_all()?])
        },
        &[spec(3)?],
    )?;
    let native = f.compile()?;
    let object = native.export_object()?;
    assert!(object.starts_with(b"\x7fELF"));
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("program.o"), object)?;
    let wrapper = format!(
        r#"
#include <stddef.h>
extern void rivet_run(const void *const *, void *const *, unsigned char *);
int main(void) {{
    const double input[] = {{1., 2., 3.}};
    const double residual[] = {{9./32., 10./32., 11./32.}};
    const void *inputs[] = {{input, residual}};
    double vector[] = {{-7., -7., -7., -7.}};
    double total[] = {{-7., -7.}};
    void *outputs[] = {{vector, total}};
    enum {{ bytes = {} }};
    _Alignas(64) unsigned char scratch[bytes + 128] = {{0}};
    rivet_run(inputs, outputs, scratch + 64);
    double expected = 0.;
    for (size_t i=0; i<3; i++) {{
        double v = input[i] + residual[i];
        if (vector[i] != v*v + input[i]) return 1;
        expected += v*v;
    }}
    if (total[0] != expected) return 2;
    if (vector[3] != -7. || total[1] != -7.) return 3;
    for (size_t i=0; i<64; i++)
        if (scratch[i] != 0 || scratch[bytes+64+i] != 0) return 4;
    return 0;
}}
"#,
        native.scratch_bytes()
    );
    fs::write(dir.path().join("wrapper.c"), wrapper)?;
    let link = Command::new("clang")
        .current_dir(dir.path())
        .args(["-o", "test", "wrapper.c", "program.o", "-lm"])
        .output()?;
    assert!(
        link.status.success(),
        "{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let status = Command::new(dir.path().join("test")).status()?;
    assert!(status.success(), "external object returned {status}");
    Ok(())
}

#[test]
fn mixed_precision_components_offsets_and_ieee_values() -> Result<()> {
    // Both narrow views are contiguous but begin partway through storage.
    // NaNs and signed zeros must survive compilation and typed output dispatch.
    let a = Tensor::from_slice(&[7f32, 0., -0., 1., f32::INFINITY, f32::NAN], 6, &CPU)?
        .narrow(0, 1, 5)?;
    let b = Tensor::from_slice(&[7f64, -0., 0., -1., f64::INFINITY, f64::NAN], 6, &CPU)?
        .narrow(0, 1, 5)?;
    let p = make_ir(
        |xs| {
            Ok(vec![
                xs[0].neg()?,
                xs[1].neg()?,
                xs[0].sqrt()?,
                xs[1].sqrt()?,
            ])
        },
        &[TensorSpec::of(&a), TensorSpec::of(&b)],
    )?;
    let native = p.compile()?;
    let args = [a, b];
    let result = native.run(&args)?;
    assert_eq!(result.len(), 4);
    for (got, want) in result.iter().zip(p.run(&args)?) {
        assert_eq!(TensorSpec::of(got), TensorSpec::of(&want));
        let x = got.to_dtype(DType::F64)?.to_vec::<f64>()?;
        let y = want.to_dtype(DType::F64)?.to_vec::<f64>()?;
        for (u, v) in x.into_iter().zip(y) {
            assert!(
                u.to_bits() == v.to_bits() || u.is_nan() && v.is_nan(),
                "{u} != {v}"
            );
        }
    }
    Ok(())
}

#[test]
fn shared_inputs_and_repeated_native_outputs_accumulate_once_per_edge() -> Result<()> {
    let p = make_ir(
        |xs| {
            let y = xs[0].mul(&xs[1])?;
            Ok(vec![y.clone(), xs[1].square()?, y])
        },
        &[spec(3)?, spec(3)?],
    )?;
    let x = Tensor::from_slice(&[1f64, 2., -3.], 3, &CPU)?.require_grad()?;
    let y = p.compile()?.run(&[x.clone(), x.clone()])?;
    // The graph must keep this executable alive after its public handle drops.
    let loss = y[0].add(&y[1])?.add(&y[2])?.sum_all()?;
    loss.backward()?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, [6., 12., -18.]);
    Ok(())
}

#[test]
fn inactive_native_directions_skip_singular_partials() -> Result<()> {
    use rivet_core::autograd::{Tangent, linearize_symbolic_many};
    let p = make_ir(
        |xs| Ok(vec![xs[0].square()?.add(&xs[1].sqrt()?)?]),
        &[spec(())?, spec(())?],
    )?;
    let native = p.compile()?;
    let x = scalar(2.)?;
    let d = scalar(3.)?;
    // A missing direction for sqrt(0) must not enter the quotient 0 / 0.
    let (_, action) = jvp(
        |t| Ok(native.run(&[t.clone(), scalar(0.)?])?.remove(0)),
        &x,
        &d,
    )?;
    assert_eq!(action.to_scalar::<f64>()?, 12.);
    let (_, lin) = linearize_symbolic_many(|args| native.run(args), &[x, scalar(4.)?])?;
    // The same cached executable must distinguish all activity patterns.
    let zero = Tangent::Zero;
    let live = Tangent::Value(d);
    for (directions, expected) in [
        ([zero.clone(), live.clone()], 0.75),
        ([live.clone(), zero], 12.),
        ([live.clone(), live], 12.75),
    ] {
        let output = lin.apply(&directions)?;
        let Tangent::Value(value) = &output[0] else {
            panic!("active direction lost")
        };
        assert_eq!(value.to_scalar::<f64>()?, expected);
    }
    Ok(())
}

#[test]
fn frozen_exponent_never_differentiates_through_log_of_a_negative_base() -> Result<()> {
    let p = make_ir(|xs| Ok(vec![xs[0].pow(&xs[1])?]), &[spec(())?, spec(())?])?;
    let native = p.compile()?;
    let exponent = scalar(3.)?;
    let f = |x: &Tensor| Ok(native.run(&[x.clone(), exponent.clone()])?.remove(0));
    let x = scalar(-2.)?;
    let (_, tangent) = jvp(f, &x, &scalar(1.)?)?;
    assert_eq!(tangent.to_scalar::<f64>()?, 12.);
    assert_eq!(grad(f)(&x)?.to_scalar::<f64>()?, 12.);
    Ok(())
}
