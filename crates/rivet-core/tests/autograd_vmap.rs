#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Generator, Result, Tensor,
    autograd::{TransformError, VmapOptions, VmapRandomness, grad, try_vmap, vmap, vmap_with},
};
const CPU: Device = Device::Cpu;

#[test]
fn axis_positions_shared_parameters_and_structured_outputs() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], [2, 3], &CPU)?;
    let w = Tensor::from_slice(&[2f64, -1.], 2, &CPU)?.require_grad()?;
    let options = VmapOptions {
        in_axes: vec![Some(-1), None],
        out_axes: vec![0, -1],
        ..Default::default()
    };
    let (values, products) = vmap_with(
        |p| Ok((p[0].dot(&p[1])?, p[0].mul(&p[1])?)),
        &[x, w.clone()],
        &options,
    )?;
    assert_eq!(values.detach().to_vec::<f64>()?, [-2., -1., 0.]);
    assert_eq!(products.dims(), [2, 3]);
    assert_eq!(
        products.detach().to_vec::<f64>()?,
        [2., 4., 6., -4., -5., -6.]
    );
    values.sum_all()?.backward()?;
    assert_eq!(w.grad()?.unwrap().to_vec::<f64>()?, [6., 15.]);
    Ok(())
}

#[test]
fn nested_maps_and_per_example_gradients_preserve_history() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], [3, 2], &CPU)?.t()?;
    let d = vmap(grad(|row| row.square()?.sum_all()));
    assert_eq!(d(&x)?.to_vec::<f64>()?, [2., 6., 10., 4., 8., 12.]);
    assert_eq!(grad(|t| d(t)?.sum_all())(&x)?.to_vec::<f64>()?, [2.; 6]);
    let nested = vmap(vmap(Tensor::square));
    assert_eq!(nested(&x)?.to_vec::<f64>()?, x.square()?.to_vec::<f64>()?);
    let empty = Tensor::zeros([0, 3], DType::F64, &CPU)?.require_grad()?;
    let y = nested(&empty)?;
    assert_eq!(y.dims(), [0, 3]);
    y.sum_all()?.backward()?;
    assert_eq!(empty.grad()?.unwrap().dims(), [0, 3]);
    Ok(())
}

#[test]
fn mapped_random_streams_are_replayable_and_empty_maps_do_not_draw() -> Result<()> {
    let x = Tensor::ones([3, 4], DType::F64, &CPU)?;
    for randomness in [VmapRandomness::Same, VmapRandomness::Different] {
        let mut generator = Generator::new(512);
        let options = VmapOptions {
            randomness,
            ..Default::default()
        };
        let result = vmap_with(
            |p| p[0].randn_like(&mut generator),
            std::slice::from_ref(&x),
            &options,
        )?;
        let mut reference = Generator::new(512);
        for i in 0..3 {
            let mut lane = if randomness == VmapRandomness::Same {
                reference.clone()
            } else {
                reference.fork(i as u64)
            };
            let expected = Tensor::randn(4, DType::F64, &CPU, &mut lane)?;
            assert_eq!(result.get(i)?.to_vec::<f64>()?, expected.to_vec::<f64>()?);
        }
        if randomness == VmapRandomness::Same {
            Tensor::randn(4, DType::F64, &CPU, &mut reference)?;
        } else {
            reference.next_u64();
        }
        assert_eq!(generator.state(), reference.state());
        let empty = Tensor::zeros([0, 4], DType::F64, &CPU)?;
        let result = vmap_with(|p| p[0].randn_like(&mut generator), &[empty], &options)?;
        assert_eq!(result.dims(), [0, 4]);
        assert_eq!(generator.state(), reference.state());
    }
    Ok(())
}

#[test]
fn callback_failures_and_implicit_draws_restore_scope() -> Result<()> {
    let x = Tensor::ones([3, 2], DType::F32, &CPU)?;
    let mut generator = Generator::new(512);
    let opts = VmapOptions::default();
    let input = std::slice::from_ref(&x);
    assert!(vmap_with(|p| p[0].rand_like(&mut generator), input, &opts).is_err());
    assert!(
        vmap_with(
            |_| Tensor::full(generator.next_f64(), (), &CPU),
            input,
            &opts
        )
        .is_err()
    );
    assert_eq!(generator.state(), 512);
    let result = try_vmap(|_| Err::<Tensor, _>("failed callback"), input, &opts);
    assert!(matches!(
        result,
        Err(TransformError::Callback("failed callback"))
    ));
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = vmap(|_| -> Result<Tensor> { panic!("interrupt") })(&x);
    }));
    assert!(unwind.is_err());
    assert_eq!(generator.next_u64(), Generator::new(512).next_u64());
    assert_eq!(vmap(Tensor::sum_all)(&x)?.to_vec::<f32>()?, [2.; 3]);
    Ok(())
}
