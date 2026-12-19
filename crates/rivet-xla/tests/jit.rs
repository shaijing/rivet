use std::sync::atomic::{AtomicUsize, Ordering};

use rivet_core::{Device, Tensor, TransformContext, TransformKind, grad, make_ir};
use rivet_xla::{Result, XlaClient, jit};

fn scalar(x: f32) -> rivet_core::Result<Tensor> {
    Tensor::from_vec(vec![x], (), &Device::Cpu)
}

#[test]
fn jit_composes_with_ad_and_staging() -> Result<()> {
    let traces = AtomicUsize::new(0);
    let client = XlaClient::cpu()?;
    let f = client.jit(|xs| {
        assert_eq!(
            TransformContext::current().unwrap().kind,
            TransformKind::Jit
        );
        assert!(xs[0].is_abstract());
        traces.fetch_add(1, Ordering::Relaxed);
        xs[0].square()
    });
    let x = scalar(3.)?;
    let derivative = |x: &Tensor| grad(|t| f.call(std::slice::from_ref(t)), x);
    assert_eq!(derivative(&x)?.to_vec0::<f32>()?, 6.);
    assert_eq!(client.cache_info().size, 0);
    assert_eq!(f.call(&[scalar(2.)?])?.to_vec0::<f32>()?, 4.);
    assert_eq!(client.cache_info().misses, 1);
    assert_eq!(grad(derivative, &x)?.to_vec0::<f32>()?, 2.);
    let p = make_ir(|xs| f.call(xs), std::slice::from_ref(x.spec()))?;
    assert!(p.pliron_ir().contains("rivet.square"));
    assert_eq!(traces.load(Ordering::Relaxed), 1);
    assert_eq!(f.cache_info().hits, 3);
    f.clear_cache();
    assert_eq!(f.call(&[x])?.to_vec0::<f32>()?, 9.);
    assert_eq!(traces.load(Ordering::Relaxed), 2);
    assert_eq!(client.cache_info().hits, 1);
    Ok(())
}

#[test]
fn concurrent_calls_share_one_trace() -> Result<()> {
    let count = AtomicUsize::new(0);
    let f = jit(|xs| {
        count.fetch_add(1, Ordering::Relaxed);
        Ok((xs[0].square()?, xs[0].neg()?))
    })?;
    std::thread::scope(|scope| {
        for i in 1..=8 {
            let f = &f;
            scope.spawn(move || {
                let t = scalar(i as f32).unwrap();
                let (sq, neg) = f.call(&[t]).unwrap();
                assert_eq!(sq.to_vec0::<f32>().unwrap(), (i * i) as f32);
                assert_eq!(neg.to_vec0::<f32>().unwrap(), -(i as f32));
            });
        }
    });
    assert_eq!(count.load(Ordering::Relaxed), 1);
    assert_eq!(f.cache_info().hits, 7);
    Ok(())
}

#[test]
fn compilation_cache_includes_constants_and_survives_clear() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = scalar(2.)?;
    let p = |v: f32| make_ir(|xs| xs[0].add(&scalar(v)?), std::slice::from_ref(x.spec()));
    let first = client.compile(&p(1.)?)?;
    client.clone().compile_stablehlo(&p(1.)?.stablehlo_ir()?)?;
    let second = client.compile(&p(2.)?)?;
    assert_eq!(client.cache_info().misses, 2);
    assert_eq!(client.cache_info().hits, 1);
    client.clear_cache();
    assert_eq!(client.cache_info().size, 0);
    for (exe, expected) in [(first, 3.), (second, 4.)] {
        assert_eq!(
            exe.run(std::slice::from_ref(&x))?[0].to_vec0::<f32>()?,
            expected
        );
    }
    Ok(())
}

#[test]
fn jit_follows_resident_inputs_and_shares_buffer_specializations() -> Result<()> {
    let f = jit(|xs| Ok((xs[0].square()?, xs[0].sum_all()?)))?;
    let host = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?;
    let (first, _) = f.call(std::slice::from_ref(&host))?;
    assert_eq!(first.device(), &Device::Cpu);

    let mut clients = vec![XlaClient::cpu()?];
    if XlaClient::cuda_device_count()? > 0 {
        clients.push(XlaClient::cuda(0)?);
    }
    for client in &clients {
        let x = host.to_device(client.device())?;
        let (y, sum) = f.call(std::slice::from_ref(&x))?;
        assert_eq!(y.device(), client.device());
        assert_eq!(sum.device(), client.device());
        assert_eq!(sum.cpu()?.to_vec0::<f32>()?, 10.);
        let (z, _) = f.call(&[y.t()?])?;
        assert_eq!(z.device(), client.device());
        assert_eq!(z.cpu()?.to_vec::<f32>()?, [1., 81., 16., 256.]);
        let buffers = f.run_buffers(&[client.put(&x)?])?;
        assert_eq!(buffers[0].spec(), y.spec());
        assert_eq!(buffers[1].to_tensor()?.to_vec0::<f32>()?, 10.);
        assert_eq!(x.same_storage(&host), client.device().is_cpu());
    }
    assert_eq!(f.cache_info().size, clients.len());
    assert_eq!(f.cache_info().hits, 1 + 2 * clients.len());
    if clients.len() > 1 {
        let cpu = clients[0].jit(|xs| xs[0].square());
        let gpu = host.to_device(clients[1].device())?;
        assert!(cpu.call(&[gpu]).is_err());
        assert_eq!(cpu.cache_info().misses, 0);
    }
    Ok(())
}

#[test]
fn outer_jit_inlines_compiled_stages_into_one_execute() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = Tensor::from_slice(&[2f32, -3.], 2, &Device::Cpu)?;
    let signature = std::slice::from_ref(x.spec());
    let square = client.compile(&make_ir(|xs| xs[0].square(), signature)?)?;
    let negate = client.compile(&make_ir(|xs| xs[0].neg(), signature)?)?;
    let fused = client.jit(|xs| {
        let sq = square.run(xs)?;
        let neg = negate.run(&sq)?;
        Ok((neg[0].add(&xs[0])?, sq[0].clone()))
    });
    for _ in 0..2 {
        let before = XlaClient::thread_execute_count();
        let (y, sq) = fused.call(std::slice::from_ref(&x))?;
        assert_eq!(XlaClient::thread_execute_count() - before, 1);
        assert_eq!(y.cpu()?.to_vec::<f32>()?, [-2., -12.]);
        assert_eq!(sq.cpu()?.to_vec::<f32>()?, [4., 9.]);
    }
    let input = client.put(&x)?;
    let before = XlaClient::thread_execute_count();
    let results = fused.run_buffers(&[input])?;
    assert_eq!(XlaClient::thread_execute_count() - before, 1);
    assert_eq!(results.len(), 2);
    Ok(())
}

#[test]
fn batch_wait_preserves_views_and_independent_outputs() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = Tensor::from_slice(&[2f32; 4096], (64, 64), client.device())?;
    let step = client.jit(|xs| xs[0].square());
    let first = step.call(std::slice::from_ref(&x))?;
    let second = step.call(&[x])?;
    let outputs = [first.t()?, second, first];
    let before = XlaClient::thread_execute_count();
    Tensor::block_until_ready_many(&[])?;
    Tensor::block_until_ready_many(&outputs)?;
    assert_eq!(XlaClient::thread_execute_count(), before);
    for output in &outputs {
        assert!(output.is_ready()?);
    }
    Ok(())
}

#[test]
fn physical_views_and_consumers_run_in_one_dispatch() -> Result<()> {
    use rivet_pjrt::PjrtClient;
    let base = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6., 7., 8.], (4, 2), &Device::Host)?;
    let client = XlaClient::cpu()?;
    let f = client.jit(|xs| xs[0].square()?.add(&xs[1]));
    let bias = Tensor::from_slice(&[1f32, 2.], (1, 2), &Device::Host)?
        .broadcast_as((2, 2))?
        .cpu()?;
    for start in [0, 1, 2, 1] {
        let x = base.narrow(0, start, 2)?.t()?.cpu()?;
        let values = x.to_vec::<f32>()?;
        let before = PjrtClient::thread_execute_count();
        let eager = x.square()?;
        assert_eq!(PjrtClient::thread_execute_count(), before + 1);
        assert_eq!(
            eager.to_vec::<f32>()?,
            values.iter().map(|v| v * v).collect::<Vec<_>>()
        );
        let before = PjrtClient::thread_execute_count();
        let result = f.call(&[x, bias.clone()])?;
        assert_eq!(PjrtClient::thread_execute_count(), before + 1);
        assert_eq!(
            result.to_vec::<f32>()?,
            values
                .iter()
                .enumerate()
                .map(|(i, v)| v * v + 1. + (i % 2) as f32)
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(f.cache_info().misses, 1);
    // One logical executable and one physical variant, including offset zero.
    assert_eq!(client.cache_info().misses, 2);
    assert_eq!(client.cache_info().hits, 3);
    Ok(())
}

#[test]
fn aligned_imported_windows_share_the_logical_program() -> Result<()> {
    let client = XlaClient::cpu()?;
    let f = client.jit(|xs| xs[0].square());
    let data = (0..128).map(|v| v as f32).collect::<Vec<_>>();
    let x = Tensor::from_slice(&data, (8, 16), &Device::Host)?.cpu()?;
    let mut pending = vec![];
    for row in [0, 4, 1, 6] {
        let window = x.narrow(0, row, 2)?;
        pending.push((row, f.call(&[window])?));
    }
    drop(x);
    for (row, result) in pending.into_iter().rev() {
        let expected = data[row * 16..(row + 2) * 16]
            .iter()
            .map(|v| v * v)
            .collect::<Vec<_>>();
        assert_eq!(result.to_vec::<f32>()?, expected);
    }
    assert_eq!(client.cache_info().misses, 1);
    Ok(())
}

#[test]
fn jit_reuses_nested_vmap_with_dynamic_windows() -> Result<()> {
    use rivet_core::vmap;
    let traces = AtomicUsize::new(0);
    let f = jit(|xs| {
        let input = (xs[0].clone(), xs[1].clone());
        vmap(
            |group| {
                vmap(
                    |(image, start)| {
                        traces.fetch_add(1, Ordering::Relaxed);
                        assert_eq!(image.dims(), [4]);
                        image.dynamic_slice(start, &[2])?.sum_all()
                    },
                    group,
                )
            },
            &input,
        )
    })?;
    let x = Tensor::arange(0i32, 24, &Device::Cpu)?.reshape((2, 3, 4))?;
    for offset in [0i32, 2] {
        let starts = Tensor::from_slice(&[offset; 6], (2, 3, 1), &Device::Cpu)?;
        let y: Tensor = f.call(&[x.clone(), starts])?;
        assert_eq!(y.dims(), [2, 3]);
        assert_eq!(
            y.to_vec::<i32>()?,
            (0..6).map(|i| 8 * i + 2 * offset + 1).collect::<Vec<_>>()
        );
    }
    assert_eq!(traces.load(Ordering::Relaxed), 1);
    assert_eq!(f.cache_info().hits, 1);
    Ok(())
}
