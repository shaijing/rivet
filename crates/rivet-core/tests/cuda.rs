use rivet_core::{Device, Result, Tensor, cuda_device_count};

#[test]
fn cuda_transfer_uses_pjrt() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?;
    let count = cuda_device_count()?;
    assert!(x.cuda(count).is_err());
    for i in 0..count {
        let y = x.t()?.cuda(i)?;
        assert_eq!(y.device(), &Device::Cuda(i));
        assert!(y.same_storage(&y.to_device(&Device::Cuda(i))?));
        assert_eq!(y.square()?.cpu()?.to_vec::<f32>()?, [1., 9., 4., 16.]);
    }
    Ok(())
}
