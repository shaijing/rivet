#![cfg(feature = "cuda-13")]
use rivet_core::{DType, Device, Tensor, make_ir};
use rivet_xla::{Error, Result, XlaClient};

#[test]
fn cuda_compile_and_execute() -> Result<()> {
    if XlaClient::cuda_device_count()? == 0 {
        return Ok(());
    }
    let client = XlaClient::cuda(0)?;
    assert_eq!(client.platform_name()?.to_lowercase(), "cuda");
    assert!(matches!(
        XlaClient::cuda(usize::MAX),
        Err(Error::InvalidDevice(_))
    ));
    let a = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (2, 3), &Device::Cpu)?;
    #[cfg(feature = "cubecl-cuda")]
    let inputs = [a.clone(), a.cuda(0)?];
    #[cfg(not(feature = "cubecl-cuda"))]
    let inputs = [a];
    for x in inputs {
        let w = Tensor::ones((3, 4), DType::F32, x.device())?;
        let p = make_ir(
            |xs| xs[0].matmul(&xs[1])?.square(),
            &[x.spec().clone(), w.spec().clone()],
        )?;
        if !x.device().is_cpu() {
            assert!(matches!(
                XlaClient::cpu()?.compile(&p),
                Err(Error::DeviceMismatch)
            ));
        }
        let exe = client.compile(&p)?;
        let y = exe.run(&[x.clone(), w])?;
        assert_eq!(y[0].device(), x.device());
        assert_eq!(
            y[0].cpu()?.to_vec::<f32>()?,
            [36., 36., 36., 36., 225., 225., 225., 225.]
        );
    }
    Ok(())
}
