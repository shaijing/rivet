#![cfg(feature = "nvidia-cuda")]

use rivet_core::{ComplexTensor, CudaDevice, DType, Device, FftNorm, Result, Tensor};

#[test]
fn event_survives_producer_drop_and_cross_thread_wait() -> Result<()> {
    let producer = CudaDevice::new(0)?;
    let consumer = producer.fork()?;
    let event = {
        let source = producer.fork()?;
        let _data = source.zeros(4096, DType::F32)?;
        source.record_event()?
    };
    drop(producer);
    let completed = std::thread::spawn(move || -> Result<_> {
        consumer.wait(&event)?;
        assert_eq!(consumer.stats().synchronizations, 0);
        let completed = consumer.record_event()?;
        consumer.synchronize()?;
        assert!(event.is_complete()?);
        assert_eq!(consumer.stats().synchronizations, 1);
        Ok(completed)
    })
    .join()
    .unwrap()?;
    completed.synchronize()?;
    assert!(completed.is_complete()?);
    Ok(())
}

#[test]
fn explicit_copy_events_and_lifetime() -> Result<()> {
    let d = CudaDevice::new(0)?;
    let stream = d.fork()?;
    assert_eq!(d.ordinal(), stream.ordinal());
    assert!(d.same_context(&stream));
    assert!(!d.name()?.is_empty());
    let t = Tensor::from_slice(&[1., 2., 3., 4., 5., 6.], [2, 3], &Device::Cpu)?.t()?;
    let y = d.upload(&t)?;
    let alias = y.clone();
    let start = d.record_event()?;
    stream.wait(&start)?;
    let z = y.copy_to(&stream)?;
    let complete = stream.record_event()?;
    drop(y);
    assert_eq!(d.stats().live_bytes, 96);
    drop(alias);
    complete.synchronize()?;
    assert!(complete.is_complete()?);
    assert_eq!(d.stats().upload_bytes, 48);
    assert_eq!(d.stats().copy_bytes, 48);
    assert_eq!(d.stats().download_bytes, 0);
    assert_eq!(z.to_cpu()?.to_vec::<f64>()?, [1., 4., 2., 5., 3., 6.]);
    drop(z);
    d.synchronize()?;
    assert_eq!(d.stats().download_bytes, 48);
    assert_eq!(d.stats().live_bytes, 0);
    assert_eq!(d.stats().peak_bytes, 96);
    assert_eq!(d.zeros([2, 0], DType::F32)?.to_cpu()?.dims(), [2, 0]);
    assert!(CudaDevice::new(usize::MAX).is_err());
    assert!(d.zeros([usize::MAX], DType::F64).is_err());
    assert_eq!(d.zeros([1], DType::I64)?.dtype(), DType::I64);
    Ok(())
}

fn input(dtype: DType) -> Result<ComplexTensor> {
    let p = Tensor::arange(0f64, 48., &Device::Cpu)?
        .reshape([2, 3, 4, 2])?
        .to_dtype(dtype)?;
    ComplexTensor::from_packed(p)
}
#[test]
fn fft_round_trip_strides_and_normalization() -> Result<()> {
    let d = CudaDevice::new(0)?;
    for dtype in [DType::F32, DType::F64] {
        let x = input(dtype)?;
        let z = d.upload_complex(&x)?;
        for dim in [-1, 1, 0] {
            for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
                for n in [None, Some(2), Some(5)] {
                    let before = d.stats();
                    let y = z.fft(dim, n, norm)?;
                    let after = d.stats();
                    assert_eq!(before.download_bytes, after.download_bytes);
                    assert_eq!(before.upload_bytes, after.upload_bytes);
                    assert!(after.kernels > before.kernels);
                    let tol = if dtype == DType::F32 { 3e-5 } else { 1e-11 };
                    assert!(x.fft(dim, n, norm)?.packed().all_close(
                        y.to_cpu()?.packed(),
                        tol,
                        tol,
                        false
                    )?);
                    if n.is_none() {
                        assert!(x.packed().all_close(
                            y.ifft(dim, n, norm)?.to_cpu()?.packed(),
                            tol,
                            tol,
                            false
                        )?);
                    }
                }
            }
        }
        assert!(z.fft(3, None, FftNorm::Ortho).is_err());
        assert!(z.fft(-1, Some(0), FftNorm::Ortho).is_err());
        let empty = ComplexTensor::from_packed(Tensor::zeros([0, 3, 2], dtype, &Device::Cpu)?)?;
        assert_eq!(
            d.upload_complex(&empty)?
                .fft(1, None, FftNorm::Backward)?
                .dims(),
            [0, 3]
        );
    }
    Ok(())
}

#[cfg(feature = "autograd")]
#[test]
fn transfer_and_fourier_adjoints() -> Result<()> {
    use rivet_core::autograd::{complex_jvp, complex_vjp, grad};
    let d = CudaDevice::new(0)?;
    let fork = d.fork()?;
    let x = input(DType::F64)?;
    let forward = |z: &ComplexTensor| {
        d.upload_complex(z)?
            .copy_to(&fork)?
            .fft(1, None, FftNorm::Ortho)?
            .to_cpu()
    };
    let (y, pb) = complex_vjp(forward, &x)?;
    let v = x.conj()?;
    let (_, dy) = complex_jvp(forward, &x, &v)?;
    let jt = pb.apply(&y)?;
    let tr = d
        .upload_complex(&y)?
        .fft_adjoint(1, FftNorm::Ortho, false)?
        .to_cpu()?;
    assert!(jt.packed().all_close(tr.packed(), 1e-11, 1e-11, false)?);
    let dot = |a: &ComplexTensor, b: &ComplexTensor| {
        a.packed().mul(b.packed())?.sum_all()?.to_scalar::<f64>()
    };
    assert!((dot(&dy, &y)? - dot(&v, &jt)?).abs() < 1e-9);
    let dx = grad(|t| d.upload(t)?.copy_to(&fork)?.to_cpu()?.square()?.sum_all())(x.packed())?;
    assert!(dx.all_close(&x.packed().add(x.packed())?, 1e-11, 1e-11, false)?);
    Ok(())
}

#[cfg(feature = "autograd")]
#[test]
fn resized_fourier_rules_dispatch_device_kernels_for_every_sweep() -> Result<()> {
    use rivet_core::autograd::{complex_grad, complex_jvp, complex_linearize};
    let d = CudaDevice::new(0)?;
    for dtype in [DType::F32, DType::F64] {
        let x = input(dtype)?;
        let v = x.conj()?;
        for inverse in [false, true] {
            for n in [2, 5] {
                let op = |z: &ComplexTensor| {
                    let input = d.upload_complex(z)?;
                    if inverse {
                        input.ifft(1, Some(n), FftNorm::Backward)?.to_cpu()
                    } else {
                        input.fft(1, Some(n), FftNorm::Backward)?.to_cpu()
                    }
                };
                let (y, l) = complex_linearize(op, &x)?;
                let before = d.stats();
                let dy = l.apply(&v)?;
                let after = d.stats();
                assert!(after.kernels > before.kernels);
                assert_eq!(
                    after.upload_bytes - before.upload_bytes,
                    v.packed().storage_bytes()
                );
                assert_eq!(
                    after.download_bytes - before.download_bytes,
                    dy.packed().storage_bytes()
                );
                let dx = l.transpose(&y)?;
                let end = d.stats();
                assert!(end.kernels > after.kernels);
                assert_eq!(
                    end.upload_bytes - after.upload_bytes,
                    y.packed().storage_bytes()
                );
                assert_eq!(
                    end.download_bytes - after.download_bytes,
                    dx.packed().storage_bytes()
                );
                let energy = |z: &ComplexTensor| op(z)?.abs_square()?.sum_all();
                let (_, hv) = complex_jvp(complex_grad(energy), &x, &v)?;
                let expected = l.transpose(&dy)?;
                let tol = if dtype == DType::F32 { 1e-4 } else { 1e-10 };
                assert!(hv.packed().all_close(
                    &expected.packed().add(expected.packed())?,
                    tol,
                    tol,
                    false
                )?);
            }
        }
    }
    Ok(())
}

#[test]
fn concurrent_copies_retain_storage_until_every_read_completes() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let len = 256 * 1024;
    let source = Tensor::arange(0f32, len as f32, &Device::Cpu)?;
    let x = device.upload(&source)?;
    let outputs = std::thread::scope(|scope| {
        let jobs = (0..4)
            .map(|_| {
                let d = device.fork()?;
                let x = x.clone();
                Ok(scope.spawn(move || x.copy_to(&d)))
            })
            .collect::<Result<Vec<_>>>()?;
        jobs.into_iter()
            .map(|j| j.join().expect("copy thread"))
            .collect::<Result<Vec<_>>>()
    })?;
    drop(x);
    let scratch = device.zeros(len, DType::F32)?;
    device.synchronize()?;
    let logical = device.stats().live_bytes;
    assert_eq!(logical, len * 4 * 5);
    if device.has_async_alloc() {
        let (used, peak) = device.pool_bytes()?;
        assert!(used >= logical as u64 && peak >= used);
        println!(
            "allocated tensor bytes={logical}, CUDA pool used={used}, CUDA pool high-water={peak}"
        );
    }
    for out in outputs {
        assert!(out.to_cpu()?.all_close(&source, 0., 0., false)?);
    }
    drop(scratch);
    device.synchronize()?;
    assert_eq!(device.stats().live_bytes, 0);
    Ok(())
}

#[test]
fn unified_tensor_execution() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let Device::Cuda(d) = &gpu else {
        unreachable!()
    };
    let cpu = &Device::Cpu;
    let x = Tensor::from_slice(&[1., 2., 3., 4., 5., 6.], [2, 3], &gpu)?;
    assert_eq!(x.device(), &gpu);
    assert!(x.cpu_view().is_err());
    assert!(x.storage_base_ptr().is_null());
    assert!(x.to_vec::<f64>().is_err());
    let t = x.t()?;
    let y = t.square()?.sum(1)?;
    let gram = x.matmul(&t)?;
    assert_eq!(d.stats().download_bytes, 0);
    assert_eq!(y.to_device(cpu)?.to_vec::<f64>()?, [17., 29., 45.]);
    assert_eq!(gram.to_device(cpu)?.to_vec::<f64>()?, [14., 32., 32., 77.]);
    assert_eq!(
        t.narrow(0, 1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .to_device(cpu)?
            .to_vec::<f32>()?,
        [2., 5., 3., 6.]
    );
    assert!(x.same_storage(&x.to_device(&gpu)?));
    assert!(!x.same_storage(&x.copy_to(&gpu)?));
    assert!(x.add(&x.to_device(cpu)?).is_err());
    assert_eq!(Tensor::zeros(1, DType::I64, &gpu)?.dtype(), DType::I64);
    Ok(())
}

#[test]
#[cfg(feature = "autograd")]
fn unified_tensor_backward() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let x = Tensor::from_slice(&[1f32, 2., 3., 4.], [2, 2], &Device::Cpu)?.require_grad()?;
    let y = x.to_device(&gpu)?;
    let b = Tensor::ones(2, DType::F32, &gpu)?.require_grad()?;
    let loss = y.broadcast_add(&b)?.square()?.sum_all()?;
    loss.backward()?;
    assert_eq!(x.grad()?.unwrap().to_vec::<f32>()?, [4., 6., 8., 10.]);
    let db = b.grad()?.unwrap();
    assert_eq!(db.device(), &gpu);
    assert_eq!(db.to_device(&Device::Cpu)?.to_vec::<f32>()?, [12., 16.]);
    Ok(())
}

#[test]
fn unified_streams_share_location_and_preserve_copy_order() -> Result<()> {
    use rivet_core::{BackendOp, DeviceLocation};
    let primary = CudaDevice::new(0)?;
    let secondary = primary.fork()?;
    let first = Device::Cuda(primary.clone());
    let second = Device::Cuda(secondary);
    assert_eq!(first, second);
    assert_eq!(first.location(), DeviceLocation::Cuda { ordinal: 0 });
    assert_eq!(first.to_string(), "cuda:0");
    assert!(first.supports(BackendOp::Matmul, DType::F64));
    assert!(first.supports(BackendOp::Qr, DType::F64));
    let a = Tensor::arange(0f64, 12., &first)?.reshape((3, 4))?;
    let b = a.t()?.narrow(0, 1, 2)?.copy_to(&second)?;
    let c = b.copy_to(&first)?;
    let sum = b.add(&c)?;
    drop((a, b, c));
    assert_eq!(primary.stats().download_bytes, 0);
    assert_eq!(sum.cpu()?.to_vec::<f64>()?, [2., 10., 18., 4., 12., 20.]);
    Ok(())
}

#[test]
#[cfg(feature = "autograd")]
fn unified_view_backward() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let x = Tensor::from_slice(&[1f64, 2., 3., 4.], 4, &gpu)?.require_grad()?;
    x.narrow(0, 1, 2)?.square()?.sum_all()?.backward()?;
    assert_eq!(x.grad()?.unwrap().cpu()?.to_vec::<f64>()?, [0., 4., 6., 0.]);
    x.zero_grad()?;
    x.unfold(0, 2, 1)?.sum_all()?.backward()?;
    assert_eq!(x.grad()?.unwrap().cpu()?.to_vec::<f64>()?, [1., 2., 2., 1.]);
    Ok(())
}

#[test]
fn unified_storage_retains_producer_stream() -> Result<()> {
    use rivet_core::{Storage, backend::BackendDevice};
    let producer = CudaDevice::new(0)?;
    let other = CudaDevice::new(0)?;
    let data = BackendDevice::ones(&producer, &[2, 3].into(), DType::F32)?;
    let t = Tensor::from_storage(Storage::Cuda(data), [2, 3], &Device::Cuda(other.clone()))?;
    t.synchronize()?;
    assert_eq!(producer.stats().synchronizations, 1);
    assert_eq!(other.stats().synchronizations, 0);
    Ok(())
}

#[test]
fn eager_strided_masks_and_index_reductions_stay_on_device() -> Result<()> {
    use rivet_core::{BackendOp, CmpOp};
    let device = CudaDevice::new(0)?;
    let gpu = Device::Cuda(device.clone());
    let cpu = Tensor::from_slice(
        &[0.0f64, 2., f64::NAN, 3., -0., 5., 1., 5.],
        [4, 2],
        &Device::Cpu,
    )?;
    let a = cpu.to_device(&gpu)?.t()?;
    let b = Tensor::from_slice(&[0.0f64, 3., 3., 5.], 4, &gpu)?;
    let left = cpu.t()?;
    let right = b.cpu()?;
    for op in [
        CmpOp::Eq,
        CmpOp::Ne,
        CmpOp::Lt,
        CmpOp::Le,
        CmpOp::Gt,
        CmpOp::Ge,
    ] {
        assert!(gpu.supports(BackendOp::from(op), DType::F64));
        let before = device.stats();
        let mask = a.cmp(&b, op)?;
        let scalar_mask = a.cmp_scalar(0f64, op)?;
        assert_eq!(device.stats().download_bytes, before.download_bytes);
        assert_eq!(device.stats().upload_bytes, before.upload_bytes);
        assert_eq!(mask.dtype(), DType::U8);
        assert_eq!(mask.device(), &gpu);
        assert_eq!(
            mask.cpu()?.to_vec::<u8>()?,
            left.cmp(&right, op)?.to_vec::<u8>()?
        );
        assert_eq!(
            scalar_mask.cpu()?.to_vec::<u8>()?,
            left.cmp_scalar(0f64, op)?.to_vec::<u8>()?
        );
    }
    let before = device.stats();
    let max = a.argmax_keepdim(1)?;
    let min = a.argmin(1)?;
    assert_eq!(max.dtype(), DType::I64);
    assert_eq!(max.dims(), &[2, 1]);
    assert_eq!(min.device(), &gpu);
    assert_eq!(device.stats().download_bytes, before.download_bytes);
    assert_eq!(max.cpu()?.to_vec::<i64>()?, [1, 2]);
    assert_eq!(min.cpu()?.to_vec::<i64>()?, [1, 0]);
    Ok(())
}

#[test]
fn eager_extrema_and_unary_dispatch() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let x = Tensor::from_slice(&[-0.0f32, 1., 2.5, 3.5, f32::NAN, 8.], [2, 3], &gpu)?;
    let clipped = x.maximum_scalar(0f32)?.minimum_scalar(4f32)?;
    assert_eq!(clipped.cpu()?.to_vec::<f32>()?, [0., 1., 2.5, 3.5, 0., 4.]);
    assert_eq!(
        clipped.t()?.round()?.cpu()?.to_vec::<f32>()?,
        [0., 4., 1., 0., 2., 4.]
    );
    assert_eq!(clipped.max(0)?.cpu()?.to_vec::<f32>()?, [3.5, 1., 4.]);
    assert_eq!(clipped.min_all()?.cpu()?.to_scalar::<f32>()?, 0.);
    assert!(x.max_all()?.cpu()?.to_scalar::<f32>()?.is_nan());
    assert_eq!(
        clipped.square()?.sqrt()?.cpu()?.to_vec::<f32>()?,
        clipped.cpu()?.to_vec::<f32>()?
    );
    Ok(())
}

#[test]
#[cfg(feature = "autograd")]
fn eager_extrema_split_tied_gradients_without_host_transfers() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let gpu = Device::Cuda(device.clone());
    let x = Tensor::from_slice(&[1f64, 3., 3., f64::NAN, 0., f64::NAN], [2, 3], &gpu)?
        .require_grad()?;
    let seed = Tensor::from_slice(&[2f64, 6.], 2, &gpu)?;
    let before = device.stats();
    x.max(1)?.backward_with(&seed)?;
    let gradient = x.grad()?.expect("CUDA leaf gradient");
    assert_eq!(gradient.device(), &gpu);
    assert_eq!(device.stats().download_bytes, before.download_bytes);
    assert_eq!(gradient.cpu()?.to_vec::<f64>()?, [0., 1., 1., 3., 0., 3.]);
    Ok(())
}

const STORAGE_TYPES: [DType; 9] = [
    DType::U8,
    DType::U32,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::BF16,
    DType::F16,
    DType::F32,
    DType::F64,
];

#[test]
fn storage_round_trip_all_dtypes() -> Result<()> {
    let d = CudaDevice::new(0)?;
    let stream = d.fork()?;
    let gpu = Device::Cuda(d.clone());
    let data = Tensor::arange(0f64, 6., &Device::Cpu)?.reshape([2, 3])?;
    for dtype in STORAGE_TYPES {
        let host = data.to_dtype(dtype)?.t()?;
        let uploaded = d.upload(&host)?;
        let copy = uploaded.copy_to(&stream)?;
        assert_eq!(copy.dtype(), dtype);
        assert_eq!(copy.storage_bytes(), 6 * dtype.size_in_bytes());
        assert_eq!(
            copy.to_cpu()?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            [0., 3., 1., 4., 2., 5.]
        );
        assert_eq!(d.zeros([0, 2], dtype)?.to_cpu()?.dims(), [0, 2]);
        let ones = Tensor::ones([2, 3], dtype, &gpu)?;
        assert_eq!(ones.dtype(), dtype);
        assert_eq!(ones.cpu()?.to_dtype(DType::F64)?.to_vec::<f64>()?, [1.; 6]);
        let view = host.to_device(&gpu)?.t()?.narrow(1, 1, 2)?;
        assert_eq!(
            view.contiguous()?
                .cpu()?
                .to_dtype(DType::F64)?
                .to_vec::<f64>()?,
            [1., 2., 4., 5.]
        );
    }
    assert_eq!(d.stats().live_bytes, 0);
    // Copies must preserve integer bits even beyond the exact range of f64.
    let values = [i64::MIN, i64::MAX, (1i64 << 54) + 1, -1];
    let x = Tensor::from_slice(&values, [2, 2], &gpu)?;
    assert_eq!(
        x.t()?.cpu()?.to_vec::<i64>()?,
        [values[0], values[2], values[1], values[3]]
    );
    Ok(())
}

#[test]
fn strided_cuda_casts_match_cpu() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let Device::Cuda(d) = &gpu else {
        unreachable!()
    };
    let input = Tensor::from_slice(
        &[
            f64::NEG_INFINITY,
            -1e25,
            -32769.,
            -3.75,
            -0.,
            0.5,
            255.9,
            256.,
            65504.,
            1e25,
            f64::INFINITY,
            f64::NAN,
            1. + 2f64.powi(-8) + 2f64.powi(-23), // BF16 rounding boundary
            1. + 2f64.powi(-11) + 2f64.powi(-30), // F16 double rounding
            2f64.powi(-24),
            2f64.powi(-133),
        ],
        [2, 8],
        &Device::Cpu,
    )?;
    for src in STORAGE_TYPES {
        let cpu = input.to_dtype(src)?;
        let cuda = cpu.to_device(&gpu)?.t()?;
        for dst in STORAGE_TYPES {
            let before = d.stats();
            let actual = cuda.to_dtype(dst)?;
            assert_eq!(actual.device(), &gpu);
            assert_eq!(actual.dtype(), dst);
            assert_eq!(before.download_bytes, d.stats().download_bytes);
            assert_eq!(before.upload_bytes, d.stats().upload_bytes);
            let expected = cpu.t()?.to_dtype(dst)?;
            if dst == DType::I64 {
                assert_eq!(actual.cpu()?.to_vec::<i64>()?, expected.to_vec::<i64>()?);
            }
            let a = actual.cpu()?.to_dtype(DType::F64)?.to_vec::<f64>()?;
            let b = expected.to_dtype(DType::F64)?.to_vec::<f64>()?;
            for (x, y) in a.into_iter().zip(b) {
                assert!(
                    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                    "{src:?} -> {dst:?}: {x} vs {y}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn pending_uploads_outlive_host_views_and_producer_stream() -> Result<()> {
    let producer = CudaDevice::new(0)?;
    let consumer = producer.fork()?;
    let mut copies = Vec::new();
    for i in 0..16i32 {
        // Alternate an offset into shared storage with a packed strided view.
        let x = Tensor::full(i, [257, 256], &Device::Cpu)?.narrow(0, 1, 256)?;
        let view = if i % 2 == 0 { x } else { x.t()? };
        let uploaded = producer.upload(&view)?;
        drop(view);
        copies.push(uploaded.copy_to(&consumer)?);
    }
    drop(producer);
    assert_eq!(consumer.stats().synchronizations, 0);
    for (i, copy) in copies.into_iter().enumerate() {
        let values = copy.to_cpu()?.to_vec::<i32>()?;
        assert_eq!(values.len(), 256 * 256);
        assert!(values.iter().all(|&v| v == i as i32));
    }
    assert_eq!(consumer.stats().live_bytes, 0);
    Ok(())
}

#[test]
fn ones_initializes_elements_past_the_first_grid_stride() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let count = 65_535 * 256 + 1;
    let output = Tensor::ones(count, DType::U8, &gpu)?;
    let values = output.cpu()?.to_vec::<u8>()?;
    assert_eq!(values.len(), count);
    assert!(values.iter().all(|&value| value == 1));
    Ok(())
}

#[test]
fn flip_and_select_match_cpu_for_all_storage_types() -> rivet_core::Result<()> {
    use rivet_core::BackendOp;

    let cuda = Device::cuda(0)?;
    let mask = Tensor::from_slice(&[0_u8, 2, 0, 255, 0, 1], [3, 2], &Device::Cpu)?.t()?;
    let mask_gpu = mask.to_device(&cuda)?;
    for dtype in [
        DType::U8,
        DType::U32,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::BF16,
        DType::F16,
        DType::F32,
        DType::F64,
    ] {
        let cpu = Tensor::arange(0f32, 12., &Device::Cpu)?
            .to_dtype(dtype)?
            .reshape([3, 4])?
            .narrow(1, 1, 2)?
            .t()?;
        let gpu = cpu.t()?.to_device(&cuda)?.t()?;
        assert!(cuda.supports(BackendOp::Flip, dtype));
        assert!(cuda.supports(BackendOp::WhereCond, dtype));
        for axes in [&[0, 1][..], &[0, 0, 1], &[]] {
            let actual = gpu
                .flip(axes)?
                .cpu()?
                .to_dtype(DType::F64)?
                .to_vec::<f64>()?;
            let expected = cpu.flip(axes)?.to_dtype(DType::F64)?.to_vec::<f64>()?;
            assert_eq!(actual, expected);
        }
        let alternative = cpu.narrow(0, 0, 1)?;
        let actual = mask_gpu.where_cond(&gpu, &alternative.to_device(&cuda)?)?;
        let expected = mask.where_cond(&cpu, &alternative)?;
        assert_eq!(actual.dtype(), dtype);
        assert_eq!(
            actual.cpu()?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            expected.to_dtype(DType::F64)?.to_vec::<f64>()?
        );
        assert!(matches!(
            gpu.flip(&[2]),
            Err(rivet_core::Error::InvalidDim { .. })
        ));
        let empty = gpu.narrow(0, 0, 0)?.flip(&[1])?;
        assert_eq!(empty.dims(), &[0, 3]);
    }
    Ok(())
}

#[test]
fn cuda_affine_products_match_cpu_and_skip_zero_coefficient_inputs() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let a = Tensor::arange(1f64, 7., &Device::Cpu)?
        .reshape([3, 2])?
        .t()?;
    let b = Tensor::arange(1f64, 7., &Device::Cpu)?.reshape([3, 2])?;
    let c = Tensor::full(2f64, [2, 2], &Device::Cpu)?.t()?;
    let (ag, bg, cg) = (a.to_device(&gpu)?, b.to_device(&gpu)?, c.to_device(&gpu)?);
    let verify = |got: Tensor, expected: Tensor| -> Result<()> {
        assert_eq!(got.device(), &gpu);
        assert_eq!(got.dims(), expected.dims());
        let values = got.cpu()?.to_vec::<f64>()?;
        for (actual, reference) in values.into_iter().zip(expected.to_vec::<f64>()?) {
            assert!((actual - reference).abs() < 1e-12);
        }
        Ok(())
    };
    verify(cg.addmm(&ag, &bg, 0.5, -2.)?, c.addmm(&a, &b, 0.5, -2.)?)?;
    verify(ag.gram(true)?, a.gram(true)?)?;
    let x = a.get(0)?;
    let y = b.t()?.get(0)?;
    let xg = x.to_device(&gpu)?;
    let yg = y.to_device(&gpu)?;
    verify(xg.outer(&yg)?, x.outer(&y)?)?;
    let cvec = c.get(0)?;
    verify(
        cvec.to_device(&gpu)?.addmv(&ag, &xg, 2., 3.)?,
        cvec.addmv(&a, &x, 2., 3.)?,
    )?;
    verify(
        cg.addr(&xg.narrow(0, 0, 2)?, &yg.narrow(0, 0, 2)?, 2., 3.)?,
        c.addr(&x.narrow(0, 0, 2)?, &y.narrow(0, 0, 2)?, 2., 3.)?,
    )?;
    let ab = a.unsqueeze(0)?.broadcast_as([2, 2, 3])?;
    let bb = b.unsqueeze(0)?;
    let cb = c.unsqueeze(0)?.broadcast_as([2, 2, 2])?;
    verify(
        cb.to_device(&gpu)?
            .baddbmm(&ab.to_device(&gpu)?, &bb.to_device(&gpu)?, 2., 3.)?,
        cb.baddbmm(&ab, &bb, 2., 3.)?,
    )?;
    verify(
        cg.addbmm(&ab.to_device(&gpu)?, &bb.to_device(&gpu)?, 2., 3.)?,
        c.addbmm(&ab, &bb, 2., 3.)?,
    )?;
    let xb = x.unsqueeze(0)?.broadcast_as([2, 3])?;
    verify(
        ab.to_device(&gpu)?.batch_mv(&xb.to_device(&gpu)?, false)?,
        ab.batch_mv(&xb, false)?,
    )?;
    let seed = Tensor::ones([2, 2], DType::F64, &Device::Cpu)?;
    verify(
        seed.to_device(&gpu)?.batch_addmv(
            &ab.to_device(&gpu)?,
            &xb.to_device(&gpu)?,
            2.,
            -3.,
            false,
        )?,
        seed.batch_addmv(&ab, &xb, 2., -3., false)?,
    )?;
    let nan_a = Tensor::full(f64::NAN, [2, 3], &gpu)?;
    let nan_c = Tensor::full(f64::NAN, [2, 2], &gpu)?;
    verify(cg.addmm(&nan_a, &bg, 0., 2.)?, c.mul_scalar(2f64)?)?;
    verify(
        nan_c.addmm(&ag, &bg, 2., 0.)?,
        a.matmul(&b)?.mul_scalar(2f64)?,
    )?;
    Ok(())
}

#[test]
fn cuda_tensor_fft_matches_cpu_for_strided_real_and_complex_inputs() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let x = Tensor::arange(0f64, 12., &Device::Cpu)?
        .reshape([3, 4])?
        .t()?;
    let z = Tensor::arange(1f64, 25., &Device::Cpu)?
        .reshape([3, 4, 2])?
        .transpose(0, 1)?;
    let xg = x.t()?.to_device(&gpu)?.t()?;
    let zg = z.transpose(0, 1)?.to_device(&gpu)?.transpose(0, 1)?;
    let check = |got: Tensor, reference: Tensor| -> Result<()> {
        assert_eq!(got.dims(), reference.dims());
        assert_eq!(got.device(), &gpu);
        for (a, b) in got
            .cpu()?
            .to_vec::<f64>()?
            .into_iter()
            .zip(reference.to_vec::<f64>()?)
        {
            assert!((a - b).abs() < 1e-10, "{a} != {b}");
        }
        Ok(())
    };
    for norm in [FftNorm::Forward, FftNorm::Backward, FftNorm::Ortho] {
        for n in [3, 4, 7] {
            check(xg.fft(0, Some(n), norm)?, x.fft(0, Some(n), norm)?)?;
            check(xg.rfft(-1, Some(n), norm)?, x.rfft(-1, Some(n), norm)?)?;
            check(
                zg.fft_complex(0, Some(n), norm)?,
                z.fft_complex(0, Some(n), norm)?,
            )?;
            check(zg.ifft(0, Some(n), norm)?, z.ifft(0, Some(n), norm)?)?;
            check(zg.irfft(-1, Some(n), norm)?, z.irfft(-1, Some(n), norm)?)?;
        }
    }
    Ok(())
}

#[test]
fn cuda_float_capabilities_cover_cpu_registry() -> Result<()> {
    let device = Device::cuda(0)?;
    for dtype in [DType::F32, DType::F64] {
        let missing = rivet_core::BackendOp::ALL
            .iter()
            .filter(|&&op| Device::Cpu.supports(op, dtype) && !device.supports(op, dtype))
            .collect::<Vec<_>>();
        assert!(missing.is_empty(), "{dtype:?} missing {missing:?}");
    }
    Ok(())
}

#[test]
fn cuda_index_order_and_reduction_paths() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let x = Tensor::from_slice(&[2f64, -1., 2., 0., 4., -1.], [2, 3], &gpu)?;
    let (sorted, ids) = x.sort_with_indices(1, false)?;
    assert_eq!(sorted.cpu()?.to_vec::<f64>()?, [-1., 2., 2., -1., 0., 4.]);
    assert_eq!(ids.cpu()?.to_vec::<i64>()?, [1, 0, 2, 2, 0, 1]);
    let indices = Tensor::from_slice(&[1i64, 0, 1], 3, &gpu)?;
    let selected = x.index_select(&indices, 0)?;
    let sums = x.zeros_like()?.index_add(&indices, &selected, 0)?;
    assert_eq!(sums.cpu()?.to_vec::<f64>()?, [2., -1., 2., 0., 8., -2.]);
    assert_eq!(
        x.cumsum(1)?.cpu()?.to_vec::<f64>()?,
        [2., 1., 3., 0., 4., 3.]
    );
    assert_eq!(
        x.cumprod(1)?.cpu()?.to_vec::<f64>()?,
        [2., -2., -4., 0., 0., 0.]
    );
    Ok(())
}

#[test]
fn cuda_solve_broadcasts_rhs_and_reports_singular_batch() -> Result<()> {
    let gpu = Device::cuda(0)?;
    let a = Tensor::from_slice(&[3., 1., 2., 4., 1., 2., 3., 4.], [2, 2, 2], &gpu)?;
    let b = Tensor::from_slice(&[1., 2., 3., 4., 5., 6.], [2, 3], &gpu)?;
    let x = a.solve(&b)?;
    let actual = a.broadcast_matmul(&x)?.cpu()?.to_vec::<f64>()?;
    for (v, expected) in actual
        .into_iter()
        .zip([1., 2., 3., 4., 5., 6.].into_iter().cycle())
    {
        assert!((v - expected).abs() < 1e-10);
    }
    let singular = Tensor::from_slice(&[3., 1., 2., 4., 1., 2., 2., 4.], [2, 2, 2], &gpu)?;
    assert!(matches!(
        singular.solve(&b),
        Err(rivet_core::Error::BatchedSingularMatrix { batch: 1, index: 1 })
    ));
    Ok(())
}
