use rivet_core::{Device, Result, Tensor, make_ir};
#[test]
fn windows() -> Result<()> {
    let x = Tensor::arange(0i32, 24, &Device::Cpu)?.reshape((2, 3, 4))?;
    let i = Tensor::from_slice(&[1i64, -3], 2, &Device::Cpu)?;
    let y = x.dynamic_slice(&i, &[1, 2])?;
    assert_eq!(y.to_vec::<i32>()?, (12..20).collect::<Vec<_>>());
    let hlo = make_ir(
        |a| a[0].dynamic_slice(&a[1], &[1, 2]),
        &[x.spec().clone(), i.spec().clone()],
    )?
    .stablehlo_ir()?;
    assert!(hlo.contains("stablehlo.dynamic_slice"), "{hlo}");
    let b = Tensor::from_slice(&[1i32, 1, 5, -1], (2, 2), &Device::Cpu)?;
    let z = x.batch_dynamic_slice(&b, &[2, 2])?;
    assert_eq!(z.to_vec::<i32>()?, [5, 6, 9, 10, 16, 17, 20, 21]);
    let ix = Tensor::from_slice(&[0i32, 1, 2, 2], (2, 2, 1), &Device::Cpu)?;
    assert_eq!(
        x.batch_gather(&ix)?.to_vec::<i32>()?,
        [0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 20, 21, 22, 23]
    );
    assert!(x.batch_dynamic_slice(&b, &[4, 2]).is_err());
    assert!(x.dynamic_slice(&i, &[2]).is_err());
    Ok(())
}

#[test]
fn empty_windows_and_batches() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?.reshape((2, 3))?;
    let i = Tensor::from_slice(&[1i32], 1, &Device::Cpu)?;
    assert_eq!(x.dynamic_slice(&i, &[0])?.dims(), [0, 3]);
    let empty = x.narrow(0, 0, 0)?;
    let idx = Tensor::from_slice::<i32, _>(&[], (0, 1), &Device::Cpu)?;
    assert_eq!(empty.batch_dynamic_slice(&idx, &[2])?.dims(), [0, 2]);
    assert_eq!(empty.batch_gather(&idx)?.dims(), [0]);
    Ok(())
}

#[cfg(feature = "cuda-13")]
#[test]
fn cuda_windows() -> Result<()> {
    if rivet_core::cuda_device_count()? == 0 {
        return Ok(());
    }
    let device = Device::Cuda(0);
    let x = Tensor::arange(0i32, 24, &device)?.reshape((2, 3, 4))?;
    let idx = Tensor::from_slice(&[1i64, 1, 5, -1], (2, 2), &device)?;
    assert_eq!(
        x.batch_dynamic_slice(&idx, &[2, 2])?
            .cpu()?
            .to_vec::<i32>()?,
        [5, 6, 9, 10, 16, 17, 20, 21]
    );
    assert_eq!(
        x.dynamic_slice(&idx.get(0)?, &[1, 1])?
            .cpu()?
            .to_vec::<i32>()?,
        [16, 17, 18, 19]
    );
    Ok(())
}
