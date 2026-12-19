//! Check both sides of the JIT boundary with independent derivative oracles.

use rivet_core::{Device, Tensor, TransformContext, jet_sparse, jvp, vjp};
use rivet_xla::{Result, jit};

fn check(device: &Device) -> Result<()> {
    let pair = jit(|xs| Ok([xs[0].mul(&xs[1])?, xs[0].add(&xs[1])?]))?;
    let f = |x: &[Tensor; 2]| pair.call(x);
    let derivatives = |args: &[Tensor]| {
        let x = [args[0].clone(), args[1].clone()];
        let direction = [args[2].clone(), args[3].clone()];
        let seed = [args[4].clone(), args[5].clone()];
        let (y, dy) = jvp(f, &x, &direction)?;
        let (_, pull) = vjp(f, &x)?;
        let dx = pull.call(&seed)?;
        let (_, hv) = jvp(|z| vjp(f, z)?.1.call(&seed), &x, &direction)?;
        // x(t) = (a + u*t + r*t^2/2, b + v*t). Missing terms are structural zeros.
        let series = [
            vec![Some(direction[0].clone()), Some(direction[1].clone())],
            vec![Some(args[6].clone()), None],
        ];
        let (_, jet) = jet_sparse(f, &x, &series, true)?;
        Ok([y, dy, dx, hv, jet[0].clone(), jet[1].clone()].concat())
    };
    let compiled = jit(derivatives)?;
    for values in [
        [2., -3., 0.5, 2., -1., 4., 3.],
        [-1., 2., 3., -0.5, 2., 1., -1.],
    ] {
        let [a, b, u, v, c, d, r]: [f64; 7] = values;
        let args = values
            .into_iter()
            .map(|n| Tensor::full(n, (), device))
            .collect::<rivet_core::Result<Vec<_>>>()?;
        let expected = [
            a * b,
            a + b,
            u * b + a * v,
            u + v,
            b * c + d,
            a * c + d,
            v * c,
            u * c,
            u * b + a * v,
            u + v,
            r * b + 2. * u * v,
            r,
        ];
        for outputs in [derivatives(&args)?, compiled.call(&args)?] {
            assert_eq!(outputs.len(), expected.len());
            for (output, value) in outputs.iter().zip(expected) {
                assert_eq!(output.device(), device);
                assert!(!output.is_tracer());
                assert_eq!(output.cpu()?.to_vec0::<f64>()?, value);
            }
        }
        assert_eq!(TransformContext::depth(), 0);
    }
    assert_eq!(pair.cache_info().misses, 1);
    assert_eq!(compiled.cache_info().misses, 1);
    assert_eq!(compiled.cache_info().hits, 1);
    Ok(())
}

#[test]
fn pjrt_cpu_transforms() -> Result<()> {
    check(&Device::Cpu)
}

#[test]
#[cfg(feature = "cuda-13")]
fn pjrt_cuda_transforms() -> Result<()> {
    if rivet_xla::XlaClient::cuda_device_count()? > 0 {
        check(&Device::Cuda(0))?;
    }
    Ok(())
}

// The two transform orders should agree because each window is local to
// one sample. Nonuniform directions and cotangents expose axis mix-ups.
fn window_energy(x: &Tensor, start: &Tensor) -> rivet_core::Result<Tensor> {
    x.dynamic_slice(start, &[2])?.square()?.sum_all()
}

fn derivatives(
    f: impl Fn(&Tensor) -> rivet_core::Result<Tensor>,
    [x, _, dx, ddx, seed]: &[Tensor; 5],
) -> rivet_core::Result<[Tensor; 5]> {
    let (y, dy) = jvp(&f, x, dx)?;
    let (_, pull) = vjp(&f, x)?;
    let adjoint = pull.call(seed)?;
    let (_, series) = rivet_core::jet(f, x, &[dx.clone(), ddx.clone()])?;
    Ok([y, dy, adjoint, series[0].clone(), series[1].clone()])
}

fn mapped_derivatives(xs: &[Tensor]) -> rivet_core::Result<[Tensor; 5]> {
    rivet_core::vmap(
        |args: &[Tensor; 5]| derivatives(|x| window_energy(x, &args[1]), args),
        &std::array::from_fn(|i| xs[i].clone()),
    )
}

fn derivatives_of_map(xs: &[Tensor]) -> rivet_core::Result<[Tensor; 5]> {
    derivatives(
        |x| rivet_core::vmap(|(a, i)| window_energy(a, i), &(x.clone(), xs[1].clone())),
        &std::array::from_fn(|i| xs[i].clone()),
    )
}

fn check_vmap_ad(client: rivet_xla::XlaClient) -> Result<()> {
    use rivet_core::{LoweringContext, LoweringTarget, make_ir};
    let device = client.device();
    let x = [1., -2., 3., 4., 5., 6., -7., 8., 9., -10., 11., 12.];
    let dx = [-2., 1., 3., 4., 1., -3., 2., 1., 2., -1., 3., -2.];
    let ddx = [3., 2., 1., 4., -2., 3., 1., -1., 3., -1., 2., 0.];
    let seed = [2f32, -1., 3.];
    for f in [mapped_derivatives, derivatives_of_map] {
        let compiled = client.jit(f);
        let mut portable = None;
        for starts in [[-1i32, 1, 9], [2, 0, 1]] {
            let matrix = |values: &[f32]| Tensor::from_slice(values, (3, 4), &Device::Cpu);
            let inputs = [
                matrix(&x)?,
                Tensor::from_slice(&starts, (3, 1), &Device::Cpu)?,
                matrix(&dx)?,
                matrix(&ddx)?,
                Tensor::from_slice(&seed, 3, &Device::Cpu)?,
            ];
            let args = inputs
                .iter()
                .map(|x| x.to_device(device))
                .collect::<rivet_core::Result<Vec<_>>>()?;
            if portable.is_none() {
                // Trace from CPU specs even for CUDA. Compile the exported
                // module directly so execution cannot fall back to IR replay.
                let plan = make_ir(f, &inputs.each_ref().map(|x| x.spec().clone()))?;
                plan.verify()?;
                let hlo = plan.stablehlo_ir_with(LoweringContext {
                    target: LoweringTarget::Portable,
                })?;
                assert!(hlo.contains("stablehlo.gather"));
                assert!(hlo.contains("stablehlo.scatter"));
                assert!(!hlo.contains("custom_call"));
                portable = Some(client.compile_stablehlo(&hlo)?);
            }
            let mut y = vec![0.; 3];
            let mut dy = vec![0.; 3];
            let mut ddy = vec![0.; 3];
            let mut adjoint = vec![0.; 12];
            for (b, start) in starts.into_iter().enumerate() {
                let offset = 4 * b + start.clamp(0, 2) as usize;
                for k in offset..offset + 2 {
                    y[b] += x[k] * x[k];
                    dy[b] += 2. * x[k] * dx[k];
                    ddy[b] += 2. * (dx[k] * dx[k] + x[k] * ddx[k]);
                    adjoint[k] = 2. * x[k] * seed[b];
                }
            }
            let expected = [y, dy.clone(), adjoint, dy, ddy];
            let eager = f(&args)?;
            let jitted = compiled.call(&args)?;
            let exported = portable.as_ref().unwrap().run(&inputs)?;
            for (mode, results, location) in [
                ("eager", eager.as_slice(), device),
                ("jit", jitted.as_slice(), device),
                ("portable", exported.as_slice(), &Device::Cpu),
            ] {
                assert_eq!(results.len(), expected.len());
                for (k, (t, values)) in results.iter().zip(&expected).enumerate() {
                    assert_eq!(t.device(), location);
                    let shape: &[usize] = if k == 2 { &[3, 4] } else { &[3] };
                    assert_eq!(t.dims(), shape);
                    assert_eq!(
                        &t.cpu()?.to_vec::<f32>()?,
                        values,
                        "{device:?} {mode} output {k}"
                    );
                }
                assert_eq!(TransformContext::depth(), 0);
            }
        }
        assert_eq!(compiled.cache_info().misses, 1);
        assert_eq!(compiled.cache_info().hits, 1);
    }
    Ok(())
}

#[test]
fn cpu_vmap_ad_and_portable() -> Result<()> {
    check_vmap_ad(rivet_xla::XlaClient::cpu()?)
}

#[cfg(feature = "cuda-13")]
#[test]
fn cuda_vmap_ad_and_portable() -> Result<()> {
    if rivet_xla::XlaClient::cuda_device_count()? > 0 {
        check_vmap_ad(rivet_xla::XlaClient::cuda(0)?)?;
    }
    Ok(())
}

fn check_mapped_jit(client: rivet_xla::XlaClient) -> Result<()> {
    use rivet_core::{DType, LoweringContext, LoweringTarget, make_ir, vmap};
    let sample = |xs: &[Tensor]| {
        let w = xs[1].reshape((1, 1, 2))?;
        let y = xs[0].conv1d(&w, None, Default::default())?;
        let z = y.matmul(&xs[1])?;
        let (draw, state) = xs[2].rng_randint(-9, 10, [5], DType::I64)?;
        Ok([z, draw, state])
    };
    let inputs = [
        Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], (2, 1, 3), &Device::Cpu)?,
        Tensor::from_slice(&[2f32, 1., 1., 3.], (2, 2, 1), &Device::Cpu)?,
        Tensor::from_slice(&[9i64, 21], 2, &Device::Cpu)?,
    ];
    let args = inputs
        .iter()
        .map(|x| x.to_device(client.device()))
        .collect::<rivet_core::Result<Vec<_>>>()?;
    let inner = client.jit(sample);
    let mapped = |xs: &[Tensor]| vmap(|row: &Vec<Tensor>| inner.call(row), &xs.to_vec());
    let plan = make_ir(mapped, &inputs.each_ref().map(|x| x.spec().clone()))?;
    let hlo = plan.stablehlo_ir_with(LoweringContext {
        target: LoweringTarget::Portable,
    })?;
    for op in [
        "stablehlo.convolution",
        "stablehlo.dot_general",
        "stablehlo.while",
    ] {
        assert!(hlo.contains(op), "{op} missing");
    }
    let portable = client.compile_stablehlo(&hlo)?;
    let expected = [9u64, 21]
        .into_iter()
        .map(|seed| Tensor::rng_state(seed, &Device::Cpu)?.rng_randint(-9, 10, [5], DType::I64))
        .collect::<rivet_core::Result<Vec<_>>>()?;
    let outer = client.jit(mapped);
    for outputs in [
        mapped(&args)?.to_vec(),
        mapped(&args)?.to_vec(),
        outer.call(&args)?.to_vec(),
        portable.run(&inputs)?,
    ] {
        assert_eq!(outputs[0].cpu()?.to_vec::<f32>()?, [15., 88.]);
        for (i, (draw, state)) in expected.iter().enumerate() {
            assert_eq!(
                outputs[1].cpu()?.narrow(0, i, 1)?.to_vec::<i64>()?,
                draw.to_vec::<i64>()?
            );
            assert_eq!(
                outputs[2].cpu()?.to_vec::<i64>()?[i],
                state.to_vec0::<i64>()?
            );
        }
    }
    // Portable export uses CPU specs. Device execution specializes once per target.
    assert_eq!(
        inner.cache_info().misses,
        1 + usize::from(client.device() != &Device::Cpu)
    );
    Ok(())
}

#[test]
fn cpu_mapped_jit() -> Result<()> {
    check_mapped_jit(rivet_xla::XlaClient::cpu()?)
}

#[cfg(feature = "cuda-13")]
#[test]
fn cuda_mapped_jit() -> Result<()> {
    if rivet_xla::XlaClient::cuda_device_count()? > 0 {
        check_mapped_jit(rivet_xla::XlaClient::cuda(0)?)?;
    }
    Ok(())
}
