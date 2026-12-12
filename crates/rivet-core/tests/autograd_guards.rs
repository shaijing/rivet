#![cfg(feature = "autograd")]

use rivet_core::{
    AdvancedIndex, DType, Device, Error, Generator, PaddingSide, Result, StftOptions, Tensor,
    autograd::{AutogradErrorKind, no_grad},
};

fn rejected<T>(operation: &str, result: Result<T>) {
    match result {
        Err(Error::Autograd(error)) => {
            assert_eq!(error.kind, AutogradErrorKind::BackwardUnsupported);
            assert_eq!(error.op, operation);
            assert_eq!(error.dtype, DType::F32);
        }
        Err(other) => panic!("{operation} returned {other} before checking tracked inputs"),
        Ok(_) => panic!("{operation} failed to guard a tracked input"),
    }
}

#[test]
fn all_tensor_positions_are_guarded_before_kernel_dispatch() -> Result<()> {
    let x = Tensor::ones([2, 2], DType::F32, &Device::Cpu)?;
    let y = x.require_grad()?;
    rejected("floor", y.floor());
    assert!(x.hypot(&y)?.requires_grad());
    assert!(y.atan2_scalar(1f32)?.requires_grad());
    assert!(y.min_dims(&[], false)?.requires_grad());
    let (v, i) = y.topk_with_indices(1, 0, true, true)?;
    assert!(v.requires_grad() && !i.requires_grad());
    let (v, m) = y.var_mean(0)?;
    assert!(v.requires_grad() && m.requires_grad());
    assert!(x.layer_norm(&[2, 2], None, Some(&y), 1e-5)?.requires_grad());
    assert!(Tensor::einsum("ij,ij->ij", &[&x, &y])?.requires_grad());
    let (batch, lengths) = Tensor::pad_sequence(&[&x, &y], 0f32, PaddingSide::Right)?;
    assert!(batch.requires_grad() && !lengths.requires_grad());
    let copied = Tensor::copy_many_to(&[x.clone(), y.clone()], &Device::Cpu)?;
    assert!(!copied[0].requires_grad() && copied[1].requires_grad());
    // An invalid float index must be caught before any index validation or data access.
    rejected(
        "advanced_index",
        x.advanced_index(&[AdvancedIndex::Tensor(&y)]),
    );
    rejected("scatter_nd", x.scatter_nd(&y, &x, true));
    assert!(x.addmm(&x, &y, 0., 0.)?.requires_grad());
    rejected("quantize", x.quantize(&y, &x, None));
    let window = y.get(0)?;
    assert!(x.stft(StftOptions::new(2), Some(&window))?.requires_grad());
    Ok(())
}

#[test]
fn exclusive_mutations_check_sources_before_writing() -> Result<()> {
    let x = Tensor::ones([2, 2], DType::F32, &Device::Cpu)?;
    let y = x.require_grad()?;
    let mut destination = Tensor::zeros([2, 2], DType::F32, &Device::Cpu)?
        .try_into_exclusive()
        .unwrap();
    rejected("copy_from", destination.copy_from(&y));
    rejected("addmm", destination.addmm(&x, &y, 1., 0.));
    assert_eq!(destination.into_tensor().to_vec::<f32>()?, [0.; 4]);
    Ok(())
}

#[test]
fn no_grad_views_and_shortcuts_do_not_escape_with_history() -> Result<()> {
    let x = Tensor::ones([2, 2], DType::F32, &Device::Cpu)?.require_grad()?;
    assert!(x.narrow(0, 0, 2)?.requires_grad());
    assert!(x.reshape([2, 2])?.requires_grad());
    assert!(x.to_device(&Device::Cpu)?.requires_grad());
    assert!(x.powi_scalar(0)?.requires_grad());
    assert!(x.roll_dims(&[], &[])?.requires_grad());
    assert!(x.iter_dim(0)?.next().unwrap()?.requires_grad());
    let mut iter = no_grad(|| x.iter_dim(0))?;
    let first = iter.next().unwrap()?;
    assert!(!first.requires_grad());
    assert!(first.same_storage(&x));

    let outputs = no_grad(|| -> Result<_> {
        Ok([
            x.narrow(0, 0, 2)?,
            x.transpose(0, 1)?,
            x.reshape([2, 2])?,
            x.to_device(&Device::Cpu)?,
            x.to_dtype(DType::F32)?,
            x.contiguous()?,
            x.squeeze_all()?,
            x.unsqueeze_dims(&[])?,
            x.mean_dims(&[], false)?,
            x.max_dims(&[], false)?,
            x.roll(0, 0)?,
            x.repeat_dim(0, 1)?,
            x.pad_constant(&[(0, 0), (0, 0)], 0f32)?,
            x.powi_scalar(1)?,
            Tensor::einsum("ij->ij", &[&x])?,
        ])
    })?;
    for view in outputs {
        assert!(view.same_storage(&x));
        assert_ne!(view.id(), x.id());
        assert!(!view.requires_grad());
    }
    assert!(x.requires_grad());
    let window = Tensor::ones(4, DType::F32, &Device::Cpu)?.require_grad()?;
    let spectrum = no_grad(|| x.stft(StftOptions::new(4), Some(&window)))?;
    assert!(!spectrum.requires_grad());
    Ok(())
}

#[test]
fn discrete_outputs_do_not_propagate_history() -> Result<()> {
    let x = Tensor::ones([2, 2], DType::F32, &Device::Cpu)?.require_grad()?;
    let scalar = Tensor::full(1f32, (), &Device::Cpu)?.require_grad()?;
    let mut rng = Generator::new(123);
    let close = x.is_close(&scalar, 0., 0., false)?;
    assert_eq!(close.to_vec::<u8>()?, [1; 4]);
    for t in [
        close,
        x.is_finite()?,
        x.argwhere()?,
        x.argsort(0, false)?,
        x.to_mask()?,
        x.multinomial(2, true, &mut rng)?,
    ] {
        assert!(!t.requires_grad());
    }
    Ok(())
}
