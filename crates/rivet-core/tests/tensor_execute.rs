use rivet_core::{DType, Device, Error, OpId, OpParams, OpResult, Result, Tensor};

#[test]
fn direct_dispatch_uses_strided_and_broadcast_layouts() -> Result<()> {
    let a = Tensor::arange(0i32, 6, &Device::Cpu)?
        .reshape((2, 3))?
        .t()?;
    let b = Tensor::ones(2, DType::I32, &Device::Cpu)?;
    let OpResult::Tensor(gt) = OpId::Gt.definition().execute(&[&a, &b], &OpParams::None)? else {
        panic!("expected mask")
    };
    assert_eq!(gt.to_vec::<u8>()?, [0, 1, 0, 1, 1, 1]);
    let OpResult::Tensor(neg) = Tensor::apply(OpId::Neg, &[&a], &OpParams::None)? else {
        panic!("expected tensor")
    };
    assert_eq!(neg.to_vec::<i32>()?, [0, -3, -1, -4, -2, -5]);
    assert!(matches!(
        Tensor::apply(OpId::Add, &[&a, &b], &OpParams::None),
        Err(Error::ShapeMismatchBinary { .. })
    ));
    let OpResult::Tensor(sum) = Tensor::apply(OpId::BroadcastAdd, &[&a, &b], &OpParams::None)?
    else {
        panic!("expected tensor")
    };
    assert_eq!(sum.to_vec::<i32>()?, [1, 4, 2, 5, 3, 6]);
    Ok(())
}

#[test]
fn method_dispatch_preserves_ownership_and_output_forms() -> Result<()> {
    let x = Tensor::arange(0f32, 6., &Device::Cpu)?.reshape((2, 3))?;
    let OpResult::Tensor(view) =
        Tensor::apply(OpId::Transpose, &[&x], &OpParams::Dims(vec![0, -1]))?
    else {
        panic!("expected view")
    };
    assert!(view.same_storage(&x));
    let OpResult::Pair(v, i) = Tensor::apply(
        OpId::TopKWithIndices,
        &[&view],
        &OpParams::TopK {
            k: 1,
            dim: -1,
            largest: true,
            sorted: true,
        },
    )?
    else {
        panic!("expected pair")
    };
    assert_eq!(v.to_vec::<f32>()?, [3., 4., 5.]);
    assert_eq!(i.to_vec::<i64>()?, [1, 1, 1]);
    let OpResult::List(indices) = Tensor::apply(OpId::Nonzero, &[&x], &OpParams::None)? else {
        panic!("expected indices")
    };
    assert_eq!(indices.len(), 2);
    assert_eq!(indices[0].dims(), [5]);
    let OpResult::Tensor(empty) = Tensor::apply(
        OpId::Zeros,
        &[],
        &OpParams::Factory {
            shape: [0, 2].into(),
            dtype: DType::U8,
            device: Device::Cpu,
        },
    )?
    else {
        panic!("expected factory output")
    };
    assert_eq!(empty.dims(), [0, 2]);
    Ok(())
}

#[test]
fn reject_missing_signatures_and_malformed_calls() -> Result<()> {
    let x = Tensor::ones(3, DType::F32, &Device::Cpu)?;
    assert!(OpId::Add.definition().can_apply());
    assert!(!OpId::Swap.definition().can_apply());
    assert!(Tensor::apply(OpId::Swap, &[&x, &x], &OpParams::None).is_err());
    assert!(Tensor::apply(OpId::Add, &[&x], &OpParams::None).is_err());
    assert!(Tensor::apply(OpId::Add, &[&x, &x], &OpParams::Dim(0)).is_err());
    assert!(Tensor::apply(OpId::Sum, &[&x], &OpParams::None).is_err());
    assert!(Tensor::apply(OpId::Transpose, &[&x], &OpParams::Dims(vec![])).is_err());
    Ok(())
}

#[test]
fn scalar_calls_preserve_integer_precision_and_check_dtype() -> Result<()> {
    use rivet_core::OpScalar;
    let n = (1i64 << 54) + 1;
    let x = Tensor::full(n, (2,), &Device::Cpu)?;
    let OpResult::Tensor(mask) =
        Tensor::apply(OpId::EqScalar, &[&x], &OpParams::Scalar(OpScalar::I64(n)))?
    else {
        panic!("expected mask")
    };
    assert_eq!(mask.to_vec::<u8>()?, [1, 1]);
    assert!(matches!(
        Tensor::apply(OpId::AddScalar, &[&x], &OpParams::Scalar(OpScalar::I32(1))),
        Err(Error::DTypeMismatch { .. })
    ));
    assert!(Tensor::apply(OpId::Powf, &[&x], &OpParams::Alpha(1.)).is_err());
    Ok(())
}

#[test]
fn registered_reduction_uses_signed_axes_and_preserves_empty_selection() -> Result<()> {
    let x = Tensor::arange(0i32, 24, &Device::Cpu)?
        .reshape([2, 3, 4])?
        .permute(&[1, 0, 2])?;
    let reduce = |id, dims| {
        Tensor::apply(
            id,
            &[&x],
            &OpParams::DimsKeep {
                dims,
                keepdim: true,
            },
        )
    };
    for (id, expected) in [
        (OpId::SumDims, [66, 210]),
        (OpId::MinDims, [0, 12]),
        (OpId::MaxDims, [11, 23]),
    ] {
        let OpResult::Tensor(y) = reduce(id, vec![-1, 0])? else {
            panic!("expected tensor")
        };
        assert_eq!(y.dims(), [1, 2, 1]);
        assert_eq!(y.to_vec::<i32>()?, expected);
        let OpResult::Tensor(alias) = reduce(id, vec![])? else {
            panic!("expected alias")
        };
        assert!(x.same_storage(&alias));
        assert!(matches!(
            reduce(id, vec![0, -3]),
            Err(Error::DuplicateAxis { .. })
        ));
    }
    Ok(())
}

#[test]
fn structured_dispatch_preserves_matrix_layout_and_parameters() -> Result<()> {
    let x = Tensor::arange(0f32, 6., &Device::Cpu)?.reshape((2, 3))?;
    let t = x.t()?;
    let seed = Tensor::ones((2, 2), DType::F32, &Device::Cpu)?;
    let OpResult::Tensor(out) = Tensor::apply(
        OpId::Addmm,
        &[&seed, &x, &t],
        &OpParams::Coefficients {
            alpha: 2.,
            beta: -1.,
        },
    )?
    else {
        panic!("expected matrix")
    };
    assert_eq!(out.to_vec::<f32>()?, [9., 27., 27., 99.]);
    assert!(
        Tensor::apply(
            OpId::Addmm,
            &[&seed, &x, &t],
            &OpParams::Affine { mul: 2., add: -1. }
        )
        .is_err()
    );
    assert!(
        Tensor::apply(
            OpId::Addmm,
            &[&x, &t],
            &OpParams::Coefficients {
                alpha: 2.,
                beta: -1.
            }
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn structured_dispatch_infers_odd_real_fft_and_pooling() -> Result<()> {
    use rivet_core::{FftNorm, Pool2dOptions};
    let x = Tensor::ones((2, 5), DType::F32, &Device::Cpu)?;
    let p = OpParams::Fft {
        dim: -1,
        n: Some(5),
        norm: FftNorm::Backward,
    };
    let OpResult::Tensor(y) = Tensor::apply(OpId::Rfft, &[&x], &p)? else {
        panic!("expected spectrum")
    };
    assert_eq!(y.dims(), [2, 3, 2]);
    let OpResult::Tensor(z) = Tensor::apply(OpId::Irfft, &[&y], &p)? else {
        panic!("expected signal")
    };
    assert!(z.to_vec::<f32>()?.iter().all(|v| (v - 1.).abs() < 1e-5));
    let image = x.unsqueeze(0)?;
    let OpResult::Tensor(pool) = Tensor::apply(
        OpId::MaxPool2d,
        &[&image],
        &OpParams::MaxPool {
            options: Pool2dOptions::new([2, 2]),
        },
    )?
    else {
        panic!("expected image")
    };
    assert_eq!(pool.dims(), [1, 1, 2]);
    Ok(())
}
