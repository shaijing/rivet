#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Generator, Result, Tensor,
    autograd::{TransformError, custom_vmap, grad, try_custom_vmap, vmap},
};
use std::cell::Cell;

const CPU: Device = Device::Cpu;

#[test]
fn one_batch_rule_handles_empty_and_nonleading_axes_and_shared_outputs() -> Result<()> {
    for n in [0, 1, 32, 1024] {
        let x = Tensor::ones([2, n], DType::F64, &CPU)?;
        let w = Tensor::from_slice(&[2f64, -1.], 2, &CPU)?;
        let calls = Cell::new(0);
        let mapped = |t: &Tensor| {
            custom_vmap(
                |size, flags, args| {
                    calls.set(calls.get() + 1);
                    assert_eq!(size, n);
                    assert_eq!(flags, [true, false]);
                    assert_eq!(args[0].dims(), [n, 2]);
                    let y = args[0].broadcast_mul(&args[1])?;
                    Ok((
                        (y, args[1].clone(), args[1].clone()),
                        vec![true, false, false],
                    ))
                },
                &[x.clone(), t.clone()],
                &[Some(-1), None],
                &[Some(-1), None, Some(1)],
            )
        };
        let (value, shared, expanded) = mapped(&w)?;
        assert_eq!(calls.get(), 1);
        assert_eq!(value.dims(), [2, n]);
        assert_eq!(shared.id(), w.id());
        assert_eq!(expanded.dims(), [2, n]);
        let expected = w.unsqueeze(1)?.broadcast_as([2, n])?;
        assert_eq!(value.to_vec::<f64>()?, expected.to_vec::<f64>()?);
        assert_eq!(expanded.to_vec::<f64>()?, expected.to_vec::<f64>()?);
        let dw = grad(|t| mapped(t)?.0.square()?.sum_all())(&w)?;
        assert_eq!(dw.to_vec1::<f64>()?, [4. * n as f64, -2. * n as f64]);
        assert_eq!(calls.get(), 2);
    }
    Ok(())
}

#[test]
fn nested_custom_batch_and_its_gradient_match_an_explicit_map() -> Result<()> {
    let x = Tensor::from_exact_iter((1..13).map(f64::from), [2, 3, 2], &CPU)?;
    let inner = |t: &Tensor| {
        custom_vmap(
            |_, _, args| Ok((args[0].square()?, vec![true])),
            std::slice::from_ref(t),
            &[Some(0)],
            &[Some(0)],
        )
    };
    let mapped = vmap(inner);
    assert_eq!(
        mapped(&x)?.to_vec::<f64>()?,
        vmap(vmap(Tensor::square))(&x)?.to_vec::<f64>()?
    );
    let dx = grad(|t| mapped(t)?.sum_all())(&x)?;
    assert_eq!(dx.to_vec::<f64>()?, x.mul_scalar(2f64)?.to_vec::<f64>()?);
    Ok(())
}

#[test]
fn callback_failures_axis_validation_and_random_guards_do_not_leak() -> Result<()> {
    let x = Tensor::ones([3, 2], DType::F64, &CPU)?;
    let inputs = std::slice::from_ref(&x);
    let axes = &[Some(0)];
    let wrong = Tensor::ones(2, DType::F64, &CPU)?;
    assert!(
        custom_vmap(
            |_, _, _| Ok((wrong.clone(), vec![true])),
            inputs,
            axes,
            axes
        )
        .is_err()
    );
    assert!(custom_vmap(|_, _, _| Ok((x.clone(), vec![true])), inputs, axes, &[None]).is_err());
    assert!(custom_vmap(|_, _, _| Ok((x.clone(), vec![])), inputs, axes, axes).is_err());
    assert!(
        custom_vmap::<_, Tensor>(
            |_, _, _| panic!("must not invoke"),
            &[x.clone(), wrong],
            axes,
            axes
        )
        .is_err()
    );
    let failure = try_custom_vmap::<_, Tensor, _>(|_, _, _| Err("rule failed"), inputs, axes);
    assert!(matches!(
        failure,
        Err(TransformError::Callback("rule failed"))
    ));
    let mut generator = Generator::new(123);
    let before = generator.state();
    assert!(
        custom_vmap(
            |_, _, _| Ok((x.rand_like(&mut generator)?, vec![true])),
            inputs,
            axes,
            axes
        )
        .is_err()
    );
    assert_eq!(generator.state(), before);
    x.rand_like(&mut generator)?;
    assert_ne!(generator.state(), before);
    Ok(())
}
