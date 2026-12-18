use rivet_core::{Device, Tensor, make_ir};
use rivet_xla::{Error, Result, XlaClient};

fn chain(client: XlaClient, device: Device) -> Result<()> {
    let x = Tensor::from_vec(vec![2f32, 3.], 2, &Device::Cpu)?;
    let program = make_ir(|xs| xs[0].square(), std::slice::from_ref(x.spec()))?;
    let exe = client.compile_stablehlo(&program.stablehlo_ir()?)?;
    let energy = client.jit(|xs| xs[0].square()?.sum_all());
    let input = client.put(&x)?;
    assert_eq!(input.spec().device, device);
    let ys = exe.run_buffers(std::slice::from_ref(&input))?;
    assert_eq!(ys[0].spec().device, device);
    let result = energy.run_buffers(&ys)?;
    assert_eq!(result[0].spec().device, device);
    assert_eq!(
        energy.run_buffers(std::slice::from_ref(&input))?[0]
            .to_tensor()?
            .to_vec0::<f32>()?,
        13.
    );
    assert_eq!(energy.cache_info().hits, 1);
    assert!(matches!(
        exe.run_buffers(&result),
        Err(Error::BufferInput(0))
    ));
    assert!(matches!(exe.run_buffers(&[]), Err(Error::Arity { .. })));
    drop((client, exe, energy, ys));
    assert_eq!(input.to_tensor()?.to_vec::<f32>()?, [2., 3.]);
    let y = result[0].to_tensor()?;
    assert!(y.device().is_cpu());
    assert_eq!(y.to_vec0::<f32>()?, 97.);
    Ok(())
}

#[test]
fn cpu_resident_chain() -> Result<()> {
    chain(XlaClient::cpu()?, Device::xla_cpu())
}

#[cfg(feature = "cuda-13")]
#[test]
fn cuda_resident_chain() -> Result<()> {
    if XlaClient::cuda_device_count()? == 0 {
        return Ok(());
    }
    let client = XlaClient::cuda(0)?;
    let x = Tensor::from_vec(vec![2f32, 3.], 2, &Device::Cpu)?;
    let cpu = XlaClient::cpu()?.put(&x)?;
    let f = client.jit(|xs| xs[0].square());
    assert!(matches!(f.run_buffers(&[cpu]), Err(Error::BufferInput(0))));
    assert_eq!(f.cache_info().misses, 0);
    chain(client, Device::xla_cuda(0))
}

#[test]
fn donation_is_explicit_and_checks_ownership_before_launch() -> Result<()> {
    let client = XlaClient::cpu()?;
    let host = Tensor::from_slice(&[2f32, 3.], 2, &Device::Cpu)?;
    let jit = client.jit(|xs| xs[0].add(&xs[1]));
    let mut xs = [client.put(&host)?, client.put(&host)?];
    let alias = xs[0].to_device_tensor()?;
    assert!(matches!(
        jit.run_buffers_donating(&mut xs, &[0]),
        Err(Error::Donation(0, _))
    ));
    drop(alias);
    assert!(!xs[0].is_donated());
    let ys = jit.run_buffers_donating(&mut xs, &[0])?;
    assert!(xs[0].is_donated());
    assert!(matches!(xs[0].to_bytes(), Err(Error::Donated)));
    assert_eq!(xs[1].to_tensor()?.to_vec::<f32>()?, [2., 3.]);
    let pending = ys[0].to_device_tensor()?.square()?;
    pending.block_until_ready()?;
    assert!(pending.is_ready()?);
    client.synchronize()?;
    assert!(ys[0].is_ready()?);
    assert_eq!(pending.cpu()?.to_vec::<f32>()?, [16., 36.]);
    Ok(())
}
