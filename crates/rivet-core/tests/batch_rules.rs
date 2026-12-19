use rivet_core::{Device, Result, Tensor, make_ir, vmap};

fn check_windows(device: Device) -> Result<()> {
    let images = Tensor::arange(0i32, 24, &device)?.reshape((2, 3, 4))?;
    let origins = Tensor::from_slice(&[1i32, 1, 0, 2], (2, 2), &device)?;
    let f = |(x, i): &(Tensor, Tensor)| {
        x.dynamic_slice(i, &[2, 2])?
            .flip(&[1])?
            .pad_with_zeros(0, 1, 0)?
            .sum_all()
    };
    let hlo = make_ir(
        |xs| vmap(f, &(xs[0].clone(), xs[1].clone())),
        &[images.spec().clone(), origins.spec().clone()],
    )?
    .stablehlo_ir()?;
    assert_eq!(hlo.matches("\"stablehlo.gather\"").count(), 1);
    assert!(!hlo.contains("custom_call"));
    let padded = vmap(|x| x.pad_constant(&[(1, 0)], -1i32), &images)?;
    assert_eq!(padded.dims(), [2, 3, 5]);
    assert_eq!(
        &padded.cpu()?.to_vec::<i32>()?[15..20],
        &[-1, 12, 13, 14, 15]
    );
    let y = vmap(f, &(images, origins))?;
    assert_eq!(y.cpu()?.to_vec::<i32>()?, [30, 66]);
    Ok(())
}

#[test]
fn cpu_windows() -> Result<()> {
    check_windows(Device::Cpu)
}

#[cfg(feature = "cuda-13")]
#[test]
fn cuda_windows() -> Result<()> {
    if rivet_core::cuda_device_count()? > 0 {
        check_windows(Device::Cuda(0))?;
    }
    Ok(())
}

#[test]
fn coordinate_updates_are_isolated() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?.reshape((2, 3))?;
    let idx = Tensor::from_slice(&[1i32, 1, 1, 0], (2, 2, 1), &Device::Cpu)?;
    let y = vmap(|(x, i)| x.scatter_nd(i, &x.gather_nd(i)?, true), &(x, idx))?;
    assert_eq!(y.to_vec::<i32>()?, [0, 3, 2, 6, 8, 5]);
    Ok(())
}

#[test]
fn empty_batch_keeps_sample_shape_constraints() -> Result<()> {
    let x = Tensor::from_slice::<f32, _>(&[], (0, 2, 3), &Device::Cpu)?;
    assert_eq!(vmap(|t| t.reshape_infer(&[-1, 2]), &x)?.dims(), [0, 3, 2]);
    assert!(vmap(|t| t.reshape((4, 2)), &x).is_err());
    assert!(vmap(|t| t.sum_dims(&[-3], false), &x).is_err());
    assert!(vmap(|t| t.pad_constant(&[(0, 1); 3], 1f32), &x).is_err());
    Ok(())
}
