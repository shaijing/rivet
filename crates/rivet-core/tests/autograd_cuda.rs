#![cfg(feature = "nvidia-cuda")]
use rivet_core::{
    CudaDevice, DType, Device, Result, Tensor,
    autograd::{TensorSpec, grad, make_ir},
};
const CPU: Device = Device::Cpu;
fn scalar(n: f64) -> Result<Tensor> {
    Tensor::full(n, (), &CPU)
}
#[test]
fn direct_program_keeps_residuals_and_transposes_on_device() -> Result<()> {
    let d = CudaDevice::new(0)?;
    let args = [
        Tensor::from_slice(&[1., 2., 3., 4.], (2, 2), &CPU)?,
        Tensor::from_slice(&[1., -1.], 2, &CPU)?,
    ];
    let p = make_ir(
        |v| Ok(vec![v[0].add(&v[1])?.square()?.sum_all()?]),
        &args.each_ref().map(TensorSpec::of),
    )?;
    let pair = p.linearize_cuda(&d)?;
    let xs = [d.upload(&args[0])?, d.upload(&args[1])?];
    let ds = [
        d.upload(&Tensor::from_slice(&[1., 0., 0., 1.], (2, 2), &CPU)?)?,
        d.upload(&Tensor::from_slice(&[1., 0.], 2, &CPU)?)?,
    ];
    let seed = d.upload(&scalar(2.)?)?;
    for remat in [false, true] {
        let before = d.stats();
        let (y, m) = pair.run(&xs, remat)?;
        let dy = m.apply(&ds)?;
        let grad = m.transpose().apply(std::slice::from_ref(&seed))?;
        let dd = m.transpose().transpose().apply(&ds)?;
        let after = d.stats();
        assert!(after.kernels > before.kernels);
        assert_eq!(before.upload_bytes, after.upload_bytes);
        assert_eq!(before.download_bytes, after.download_bytes);
        assert_eq!(before.synchronizations, after.synchronizations);
        assert_eq!(m.rematerializes(), remat);
        assert_eq!(m.captured_bytes(), if remat { 48 } else { 32 });
        assert_eq!(y[0].to_cpu()?.to_scalar::<f64>()?, 30.);
        assert_eq!(dy[0].to_cpu()?.to_scalar::<f64>()?, 22.);
        assert_eq!(dd[0].to_cpu()?.to_scalar::<f64>()?, 22.);
        assert_eq!(grad[0].to_cpu()?.to_vec::<f64>()?, [8., 4., 16., 12.]);
        assert_eq!(grad[1].to_cpu()?.to_vec::<f64>()?, [24., 16.]);
    }
    Ok(())
}
#[test]
fn explicit_copy_round_trip_supports_mixed_orders() -> Result<()> {
    let d = CudaDevice::new(0)?;
    let p = make_ir(
        |v| Ok(vec![v[0].square()?.mul(&v[0])?]),
        &[TensorSpec::of(&scalar(1.)?)],
    )?;
    let f = p.compile_cuda(&d)?;
    let loss = |x: &Tensor| f.run(&[d.upload(x)?])?[0].to_cpu();
    let x = scalar(3.)?;
    assert_eq!(grad(loss)(&x)?.to_scalar::<f64>()?, 27.);
    assert_eq!(grad(grad(loss))(&x)?.to_scalar::<f64>()?, 18.);
    assert_eq!(grad(grad(grad(loss)))(&x)?.to_scalar::<f64>()?, 6.);
    Ok(())
}
#[test]
fn batched_matmul_index_collision_and_empty() -> Result<()> {
    let d = CudaDevice::new(0)?;
    let ids = Tensor::from_slice(&[1i64, 0, 1], 3, &CPU)?;
    let p = make_ir(
        |v| Ok(vec![v[0].matmul(&v[1])?.index_select(&ids, 1)?.sum_all()?]),
        &[
            TensorSpec::new((2, 3), DType::F32, CPU)?,
            TensorSpec::new((3, 2), DType::F32, CPU)?,
        ],
    )?;
    for n in [0, 1, 4] {
        let batch = p.grad()?.vmap(n, &[Some(0), None], &[Some(0)])?;
        let x = Tensor::arange(0f32, (n * 6) as f32, &CPU)?.reshape((n, 2, 3))?;
        let b = Tensor::arange(1f32, 7., &CPU)?.reshape((3, 2))?;
        let inputs = [d.upload(&x)?, d.upload(&b)?];
        let expected = batch.run(&[x, b])?;
        let compiled = batch.compile_cuda(&d)?;
        let out = compiled.run(&inputs)?;
        for (a, b) in out.iter().zip(expected) {
            assert_eq!(a.dims(), b.dims());
            assert_eq!(a.to_cpu()?.to_vec::<f32>()?, b.to_vec::<f32>()?);
        }
    }
    Ok(())
}

#[test]
fn dense_and_batched_gemm_differentiate_both_sides() -> Result<()> {
    let d = CudaDevice::new(0)?;
    for dtype in [DType::F32, DType::F64] {
        let p = make_ir(
            |a| Ok(vec![a[0].matmul(&a[1])?]),
            &[
                TensorSpec::new([2, 3], dtype, CPU)?,
                TensorSpec::new([3, 4], dtype, CPU)?,
            ],
        )?;
        for batch in [None, Some(3)] {
            let p = if let Some(n) = batch {
                p.vmap(n, &[Some(0)], &[Some(0)])?
            } else {
                p.clone()
            };
            let mut args = vec![];
            for s in p.inputs() {
                args.push(
                    Tensor::arange(1f64, s.shape.elem_count() as f64 + 1., &CPU)?
                        .reshape(&s.shape)?
                        .to_dtype(dtype)?,
                );
            }
            let cuda = args
                .iter()
                .map(|x| d.upload(x))
                .collect::<Result<Vec<_>>>()?;
            let (y, map) = p.linearize_cuda(&d)?.run(&cuda, false)?;
            let (expected, cpu) = p.linearize()?.run(&args)?;
            assert_eq!(
                y[0].to_cpu()?.to_dtype(DType::F64)?.to_vec::<f64>()?,
                expected[0].to_dtype(DType::F64)?.to_vec::<f64>()?
            );
            let backward = map.transpose().apply(&y)?;
            for (value, reference) in backward.iter().zip(cpu.transpose()?.apply(&expected)?) {
                assert!(value.to_cpu()?.all_close(&reference, 0., 0., false)?)
            }
        }
    }
    Ok(())
}

#[test]
fn shard_reassemble_and_reduce_gradients() -> Result<()> {
    use rivet_core::autograd::{CudaMesh, grad_wrt};
    let a = CudaDevice::new(0)?;
    let b = if CudaDevice::count()? > 1 {
        CudaDevice::new(1)?
    } else {
        a.fork()?
    };
    if std::env::var("RIVET_REQUIRE_MULTI_GPU").as_deref() == Ok("1") {
        assert_ne!(
            a.ordinal(),
            b.ordinal(),
            "multi-GPU validation requires two visible CUDA devices"
        );
    }
    let mesh = CudaMesh::new(&[a.clone(), b.clone()])?;
    assert!(CudaMesh::new(&[a.clone(), a.clone()]).is_err());
    let p = make_ir(
        |v| Ok(vec![v[0].mul(&v[1])?.sum_all()?]),
        &[
            TensorSpec::new(2, DType::F64, CPU)?,
            TensorSpec::new((), DType::F64, CPU)?,
        ],
    )?;
    let executable = mesh.compile(&p)?;
    let loss = |v: &[Tensor]| {
        let shards = mesh.shard(&a.upload(&v[0])?, 0)?;
        let weights = mesh.replicate(&a.upload(&v[1])?)?;
        let ranks = shards
            .into_iter()
            .zip(weights)
            .map(|(x, w)| vec![x, w])
            .collect::<Vec<_>>();
        let sums = executable
            .run(&ranks)?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        mesh.sum(&sums)?.to_cpu()
    };
    let x = Tensor::arange(1f64, 5., &CPU)?;
    let xs = [x.clone(), scalar(-3.)?];
    let gradients = grad_wrt(loss, [0, 1])?(&xs)?;
    assert_eq!(gradients[0].to_vec::<f64>()?, [-3.; 4]);
    assert_eq!(gradients[1].to_scalar::<f64>()?, 10.);
    let single = make_ir(
        |v| Ok(vec![v[0].mul(&v[1])?.sum_all()?]),
        &xs.each_ref().map(TensorSpec::of),
    )?
    .compile_cuda(&a)?;
    let reference = |v: &[Tensor]| single.run(&[a.upload(&v[0])?, a.upload(&v[1])?])?[0].to_cpu();
    assert_eq!(
        loss(&xs)?.to_scalar::<f64>()?,
        reference(&xs)?.to_scalar::<f64>()?
    );
    for (sharded, full) in gradients.iter().zip(grad_wrt(reference, [0, 1])?(&xs)?) {
        assert_eq!(
            sharded.flatten_all()?.to_vec::<f64>()?,
            full.flatten_all()?.to_vec::<f64>()?
        );
    }
    for device in mesh.devices() {
        for record in [false, true] {
            let f = |t: &Tensor| {
                let source = device.upload(t)?;
                let copies = if record {
                    mesh.replicate(&source)?
                } else {
                    rivet_core::autograd::no_grad(|| mesh.replicate(&source))?
                };
                assert!(source.requires_grad());
                assert!(copies.iter().all(|c| c.requires_grad() == record));
                t.add(&mesh.sum(&copies)?.to_cpu()?)?.sum_all()
            };
            let expected = if record { 3. } else { 1. };
            assert_eq!(grad(f)(&x)?.to_vec::<f64>()?, [expected; 4]);
        }
    }
    let pieces = mesh.shard(&a.upload(&x)?, -1)?;
    let reconstructed = mesh.all_gather(&pieces, -1)?;
    let result = mesh.reduce_scatter_sum(&reconstructed, -1)?;
    assert_eq!(
        mesh.gather(&result, 0)?.to_cpu()?.to_vec::<f64>()?,
        [2., 4., 6., 8.]
    );
    for t in mesh.all_reduce_sum(&pieces)? {
        assert_eq!(t.to_cpu()?.to_vec::<f64>()?, [4., 6.]);
    }
    Ok(())
}

#[test]
fn donation_orders_after_async_reads_and_respects_live_residuals() -> Result<()> {
    let d = CudaDevice::new(0)?;
    let reader = d.fork()?;
    let spec = TensorSpec::new(65536, DType::F32, CPU)?;
    let p = make_ir(|a| Ok(vec![a[0].square()?]), &[spec])?;
    let square = p.compile_cuda(&d)?;
    let x = Tensor::full(3f32, 65536, &CPU)?;
    let buffer = d.upload(&x)?;
    let saved = buffer.copy_to(&reader)?;
    let count = d.stats().allocations;
    let (outputs, reused) = square.run_donated(vec![buffer], 0)?;
    assert!(reused);
    assert_eq!(d.stats().allocations, count);
    assert!(saved.to_cpu()?.all_close(&x, 0., 0., false)?);
    assert!(
        outputs[0]
            .to_cpu()?
            .all_close(&x.square()?, 0., 0., false)?
    );
    let buffer = d.upload(&x)?;
    let (_, map) = p
        .linearize_cuda(&d)?
        .run(std::slice::from_ref(&buffer), false)?;
    assert!(!square.run_donated(vec![buffer], 0)?.1);
    let v = d.upload(&x.ones_like()?)?;
    assert!(
        map.apply(&[v])?[0]
            .to_cpu()?
            .all_close(&x.add(&x)?, 0., 0., false)?
    );
    Ok(())
}

#[test]
fn cuda_conv_batches_positions_and_contracts_weight_gradients() -> Result<()> {
    use rivet_core::{ConvOptions, RandomKey, SpatialLayout};

    let gpu = Device::cuda(0)?;
    let key = RandomKey::new(42);
    let input = key.uniform([3, 4, 8, 9], DType::F64, &CPU)?;
    let weight = key.fold_in(0).normal([6, 2, 2, 3], DType::F64, &CPU)?;
    let bias = key.fold_in(1).normal([6], DType::F64, &CPU)?;
    let compare = |value: &Tensor, expected: &Tensor| -> Result<()> {
        assert_eq!(value.shape(), expected.shape());
        let values = value.detach().to_device(&CPU)?.to_vec::<f64>()?;
        for (actual, expected) in values.into_iter().zip(expected.detach().to_vec::<f64>()?) {
            assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
        }
        Ok(())
    };

    for layout in [SpatialLayout::ChannelsFirst, SpatialLayout::ChannelsLast] {
        let options = ConvOptions {
            groups: 2,
            padding: [1, 2],
            stride: [2, 1],
            dilation: [2, 1],
            layout,
            ..Default::default()
        };
        let input = if layout == SpatialLayout::ChannelsLast {
            input.permute(&[0, 2, 3, 1])?
        } else {
            input.clone()
        };
        let cpu = [&input, &weight, &bias].map(Tensor::require_grad);
        let [x, w, b] = cpu;
        let cpu = [x?, w?, b?];
        let gpu_inputs = [&input, &weight, &bias].map(|t| t.to_device(&gpu)?.require_grad());
        let [x, w, b] = gpu_inputs;
        let gpu_inputs = [x?, w?, b?];

        let expected = cpu[0].conv2d(&cpu[1], Some(&cpu[2]), options)?;
        let actual = gpu_inputs[0].conv2d(&gpu_inputs[1], Some(&gpu_inputs[2]), options)?;
        assert!(actual.is_contiguous());
        compare(&actual, &expected)?;
        let seed = key
            .fold_in(2)
            .normal(expected.shape().clone(), DType::F64, &CPU)?;
        expected.backward_with(&seed)?;
        actual.backward_with(&seed.to_device(&gpu)?)?;
        for (actual, expected) in gpu_inputs.iter().zip(&cpu) {
            compare(
                &actual.grad()?.expect("CUDA gradient"),
                &expected.grad()?.expect("CPU gradient"),
            )?;
        }
    }

    let empty = Tensor::zeros([0, 4, 8, 9], DType::F64, &gpu)?;
    let options = ConvOptions {
        groups: 2,
        ..Default::default()
    };
    let output = empty.conv2d(&weight.to_device(&gpu)?, None, options)?;
    assert_eq!(output.dims(), [0, 6, 7, 7]);
    Ok(())
}

#[test]
fn cudnn_conv_forward_and_adjoint_paths() -> Result<()> {
    use rivet_core::{ConvOptions, RandomKey, SpatialLayout, autograd::jvp};

    let gpu = Device::cuda(0)?;
    let Device::Cuda(handle) = &gpu else {
        unreachable!()
    };
    let key = RandomKey::new(17);
    let x = key.uniform([3, 4, 7, 9], DType::F32, &CPU)?;
    let w = key.fold_in(1).uniform([6, 2, 3, 3], DType::F32, &CPU)?;
    let options = ConvOptions {
        groups: 2,
        padding: [1; 2],
        stride: [2; 2],
        ..Default::default()
    };
    let reference = x.conv2d(&w, None, options)?;
    let device_x = x.to_device(&gpu)?;
    let device_w = w.to_device(&gpu)?;
    let _warmup = device_x.conv2d(&device_w, None, options)?;
    let start = handle.stats().kernels;
    let result = device_x.conv2d(&device_w, None, options)?;
    if std::env::var_os("RIVET_TEST_REQUIRE_CUDNN").is_some() {
        assert_eq!(
            handle.stats().kernels - start,
            1,
            "expected a cuDNN forward call"
        );
    }
    assert_close(&result, &reference, 1e-4)?;

    let dir = key
        .fold_in(2)
        .uniform(x.shape().clone(), DType::F32, &CPU)?;
    let (_, cpu_jvp) = jvp(|x| x.conv2d(&w, None, options), &x, &dir)?;
    let (_, gpu_jvp) = jvp(
        |x| x.conv2d(&device_w, None, options),
        &device_x,
        &dir.to_device(&gpu)?,
    )?;
    assert_close(&gpu_jvp, &cpu_jvp, 1e-4)?;

    // Compare nested reverse mode through dX and dW separately.
    let (_, gpu_dw) = jvp(
        |w| grad(|x| x.conv2d(w, None, options)?.square()?.sum_all())(&device_x),
        &device_w,
        &device_w.ones_like()?,
    )?;
    let (_, cpu_dw) = jvp(
        |w| grad(|x| x.conv2d(w, None, options)?.square()?.sum_all())(&x),
        &w,
        &w.ones_like()?,
    )?;
    assert_close(&gpu_dw, &cpu_dw, 2e-4)?;

    // The same backend handles the transpose as backward-data with the
    // matching forward signature, including trailing output padding.
    let transpose = ConvOptions {
        layout: SpatialLayout::ChannelsLast,
        output_padding: [0, 1],
        ..options
    };
    let activation = reference.permute(&[0, 2, 3, 1])?;
    let cpu_x = activation.require_grad()?;
    let cpu_w = w.require_grad()?;
    let gpu_x = activation.to_device(&gpu)?.require_grad()?;
    let gpu_w = device_w.require_grad()?;
    let expected = cpu_x.conv_transpose2d(&cpu_w, None, transpose)?;
    let actual = gpu_x.conv_transpose2d(&gpu_w, None, transpose)?;
    assert_close(&actual, &expected, 1e-4)?;
    expected.sum_all()?.backward()?;
    actual.sum_all()?.backward()?;
    assert_close(
        &gpu_x.grad()?.expect("input gradient"),
        &cpu_x.grad()?.expect("input gradient"),
        1e-4,
    )?;
    assert_close(
        &gpu_w.grad()?.expect("weight gradient"),
        &cpu_w.grad()?.expect("weight gradient"),
        1e-4,
    )?;
    Ok(())
}

fn assert_close(actual: &Tensor, expected: &Tensor, atol: f32) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape());
    let actual = actual.detach().to_device(&CPU)?.to_dtype(DType::F32)?;
    let expected = expected.detach().to_device(&CPU)?.to_dtype(DType::F32)?;
    for (a, b) in actual
        .to_vec::<f32>()?
        .into_iter()
        .zip(expected.to_vec::<f32>()?)
    {
        assert!((a - b).abs() <= atol + b.abs() * 1e-5, "{a} != {b}");
    }
    Ok(())
}

#[test]
fn cudnn_conv_half_and_bfloat16_autocast() -> Result<()> {
    use rivet_core::{
        ConvOptions, RandomKey,
        autograd::{MixedPrecision, autocast},
    };
    let device = Device::cuda(0)?;
    let key = RandomKey::new(8);
    let x = key.uniform([2, 8, 8, 8], DType::F32, &CPU)?;
    let w = key.fold_in(1).uniform([8, 8, 3, 3], DType::F32, &CPU)?;
    let options = ConvOptions {
        padding: [1; 2],
        ..Default::default()
    };
    for dtype in [DType::F16, DType::BF16] {
        let policy = MixedPrecision::new(dtype)?;
        let cpu_x = x.require_grad()?;
        let cpu_w = w.require_grad()?;
        let gpu_x = x.to_device(&device)?.require_grad()?;
        let gpu_w = w.to_device(&device)?.require_grad()?;
        let expected = autocast(policy, || cpu_x.conv2d(&cpu_w, None, options))?;
        let actual = autocast(policy, || gpu_x.conv2d(&gpu_w, None, options))?;
        let atol = if dtype == DType::F16 { 0.01 } else { 0.08 };
        assert_eq!(actual.dtype(), DType::F32);
        assert_close(&actual, &expected, atol)?;
        actual.sum_all()?.backward()?;
        expected.sum_all()?.backward()?;
        assert_close(
            &gpu_x.grad()?.expect("input gradient"),
            &cpu_x.grad()?.expect("input gradient"),
            1e-4,
        )?;
        assert_close(
            &gpu_w.grad()?.expect("weight gradient"),
            &cpu_w.grad()?.expect("weight gradient"),
            1e-4,
        )?;

        let low_x = x.to_device(&device)?.to_dtype(dtype)?;
        let low_w = w.to_device(&device)?.to_dtype(dtype)?;
        let low_y = low_x.conv2d(&low_w, None, options)?;
        assert_eq!(low_y.dtype(), dtype);
        assert_close(&low_y, &expected, atol)?;
    }
    Ok(())
}

#[test]
fn frozen_cuda_schedule_survives_gaps_in_source_locations() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let x = Tensor::from_slice(&[1., 2., 3.], 3, &CPU)?;
    let p = make_ir(
        |args| {
            let a = args[0].square()?;
            let b = args[0].square()?;
            Ok(vec![a.add(&b)?.sum_all()?, a])
        },
        &[TensorSpec::of(&x)],
    )?;
    let snapshot = p.freeze(true)?;
    assert_eq!(snapshot.source_indices(), [0, 2, 3]);
    let executable = snapshot.compile_cuda(&device)?;
    let results = executable.run(&[device.upload(&x)?])?;
    assert_eq!(results[0].to_cpu()?.to_scalar::<f64>()?, 28.);
    assert_eq!(results[1].to_cpu()?.to_vec::<f64>()?, [1., 4., 9.]);
    Ok(())
}

#[test]
fn planned_coefficient_replay_stays_on_device() -> Result<()> {
    use rivet_core::autograd::RematPolicy;
    let device = CudaDevice::new(0)?;
    let x = scalar(1.)?;
    let p = make_ir(|a| Ok(vec![a[0].square()?.exp()?]), &[TensorSpec::of(&x)])?;
    let pair = p.linearize_cuda_with_policy(&device, RematPolicy::MemoryBudget(0))?;
    assert_eq!(pair.residual_schema().activation_bytes(), 0);
    let args = [device.upload(&x)?];
    let before = device.stats();
    let (_, map) = pair.run(&args, false)?;
    assert!(map.rematerializes());
    assert_eq!(map.captured_bytes(), 8);
    let dx = map.transpose().apply(&args)?;
    let after = device.stats();
    assert_eq!(before.upload_bytes, after.upload_bytes);
    assert_eq!(before.download_bytes, after.download_bytes);
    assert!((dx[0].to_cpu()?.to_scalar::<f64>()? - 2. * 1f64.exp()).abs() < 1e-12);
    Ok(())
}
