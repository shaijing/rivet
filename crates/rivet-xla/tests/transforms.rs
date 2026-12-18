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
fn native_and_pjrt_cpu_transforms() -> Result<()> {
    check(&Device::Cpu)?;
    check(&Device::xla_cpu())
}

#[test]
#[cfg(feature = "cuda-13")]
fn pjrt_cuda_transforms() -> Result<()> {
    if rivet_xla::XlaClient::cuda_device_count()? > 0 {
        check(&Device::xla_cuda(0))?;
    }
    Ok(())
}
