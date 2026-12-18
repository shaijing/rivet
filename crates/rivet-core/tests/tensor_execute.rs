use rivet_core::{DType, Device, Error, OpId, OpParams, OpResult, Result, Tensor};

#[test]
fn direct_dispatch_uses_strided_and_broadcast_layouts() -> Result<()> {
    let a = Tensor::arange(0i32, 6, &Device::Cpu)?
        .reshape((2, 3))?
        .t()?;
    let b = Tensor::ones(2, DType::I32, &Device::Cpu)?;
    let OpResult::Tensor(gt) = OpId::Gt.primitive().bind(&[&a, &b], &OpParams::None)? else {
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
    assert!(OpId::Add.primitive().can_apply());
    assert!(!OpId::Swap.primitive().can_apply());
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

#[test]
fn view_factory_and_composite_signatures_are_complete() {
    use rivet_core::{ExclusiveTensor, OpKind};
    for id in OpId::all().iter().copied() {
        let def = id.primitive();
        match def.kind {
            OpKind::View | OpKind::Factory | OpKind::Composite => assert!(def.can_apply(), "{id}"),
            OpKind::InPlace => {
                assert!(!def.can_apply());
                assert!(ExclusiveTensor::apply_ops().any(|op| op == id), "{id}");
            }
            _ => (),
        }
    }
}

#[test]
fn lazy_views_and_invalid_advanced_indices() -> Result<()> {
    let x = Tensor::arange(0i64, 6, &Device::Cpu)?.reshape((2, 3))?;
    let OpResult::Iterator(mut iter) = Tensor::apply(OpId::IterDim, &[&x], &OpParams::Dim(-1))?
    else {
        panic!("iterator")
    };
    assert_eq!(iter.len(), 3);
    let first = iter.next().unwrap()?;
    assert!(first.same_storage(&x));
    assert_eq!(first.to_vec::<i64>()?, [0, 3]);
    let mask = Tensor::ones((2, 3), DType::U8, &Device::Cpu)?;
    assert!(
        Tensor::apply(
            OpId::AdvancedIndex,
            &[&x, &mask],
            &OpParams::Advanced {
                indices: vec![],
                array_positions: vec![1]
            }
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn factory_endpoints_and_generator_state_are_exact() -> Result<()> {
    use rivet_core::{Generator, OpScalar};
    let start = (1_i64 << 54) + 1;
    let OpResult::Tensor(y) = Tensor::apply(
        OpId::ArangeStep,
        &[],
        &OpParams::Arange {
            start: OpScalar::I64(start),
            end: OpScalar::I64(start + 6),
            step: Some(OpScalar::I64(2)),
            device: Device::Cpu,
        },
    )?
    else {
        panic!("range")
    };
    assert_eq!(y.to_vec::<i64>()?, [start, start + 2, start + 4]);
    let mut a = Generator::new(91);
    let mut b = a.clone();
    let args = OpParams::Factory {
        shape: [2, 3].into(),
        dtype: DType::F32,
        device: Device::Cpu,
    };
    assert!(Tensor::apply_with_rng(OpId::Ones, &[], &args, &mut a).is_err());
    let OpResult::Tensor(x) = Tensor::apply_with_rng(OpId::Randn, &[], &args, &mut a)? else {
        panic!("random")
    };
    let expected = Tensor::randn([2, 3], DType::F32, &Device::Cpu, &mut b)?;
    assert_eq!(x.to_vec::<f32>()?, expected.to_vec::<f32>()?);
    assert_eq!(a.next_u64(), b.next_u64());
    Ok(())
}

#[test]
fn exclusive_registry_distinguishes_read_and_write_operands() -> Result<()> {
    use rivet_core::ExclusiveOperand::{Read, Write};
    let x = Tensor::ones(3, DType::F64, &Device::Cpu)?;
    let mut a = Tensor::zeros(3, DType::F64, &Device::Cpu)?
        .try_into_exclusive()
        .unwrap();
    let mut b = Tensor::full(4f64, 3, &Device::Cpu)?
        .try_into_exclusive()
        .unwrap();
    assert!(a.apply(OpId::Add, Read(&[&x]), &OpParams::None).is_err());
    assert!(matches!(
        Tensor::apply(OpId::Swap, &[&x, &x], &OpParams::None),
        Err(Error::InvalidArgument {
            reason: "requires exclusive tensor access",
            ..
        })
    ));
    assert!(a.apply(OpId::Swap, Read(&[&x]), &OpParams::None).is_err());
    assert!(
        a.apply(OpId::Axpy, Write(&mut b), &OpParams::Alpha(1.))
            .is_err()
    );
    a.apply(OpId::Axpy, Read(&[&x]), &OpParams::Alpha(2.))?;
    a.apply(OpId::Swap, Write(&mut b), &OpParams::None)?;
    assert_eq!(a.into_tensor().to_vec::<f64>()?, [4.; 3]);
    assert_eq!(b.into_tensor().to_vec::<f64>()?, [2.; 3]);
    Ok(())
}

#[test]
fn registered_index_and_join_kernels_preserve_layout_and_axis_semantics() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?
        .reshape((2, 3))?
        .t()?;
    let indices = Tensor::arange(0i64, 2, &Device::Cpu)?.flip(&[0])?;
    let OpResult::Tensor(selected) =
        Tensor::apply(OpId::IndexSelect, &[&x, &indices], &OpParams::Dim(-1))?
    else {
        panic!("expected tensor")
    };
    assert_eq!(selected.to_vec::<i32>()?, [3, 0, 4, 1, 5, 2]);
    let OpResult::Tensor(repeated) =
        Tensor::apply(OpId::Flip, &[&x], &OpParams::Dims(vec![1, -1]))?
    else {
        panic!("expected tensor")
    };
    assert_eq!(repeated.to_vec::<i32>()?, x.to_vec::<i32>()?);
    assert!(!repeated.same_storage(&x));
    let OpResult::Tensor(stacked) =
        Tensor::apply(OpId::Stack, &[&x, &selected], &OpParams::Dim(-1))?
    else {
        panic!("expected tensor")
    };
    assert_eq!(stacked.dims(), &[3, 2, 2]);
    assert_eq!(
        stacked.to_vec::<i32>()?,
        [0, 3, 3, 0, 1, 4, 4, 1, 2, 5, 5, 2]
    );
    assert!(x.index_select(&indices, usize::MAX).is_err());
    assert!(Tensor::cat(&[&x, &x.t()?], 0).is_err());
    assert!(Tensor::apply(OpId::Scatter, &[&x, &indices, &x], &OpParams::Dim(0)).is_err());
    assert!(Tensor::apply(OpId::Gather, &[&x, &x], &OpParams::Dims(vec![0])).is_err());
    Ok(())
}

#[test]
fn registered_fills_preserve_exact_values_and_validate_scalar_types() -> Result<()> {
    use rivet_core::OpScalar;
    let indices = Tensor::arange(0i64, 2, &Device::Cpu)?;
    let fill = |off_value| OpParams::OneHotFill {
        num_classes: 2,
        dim: -1,
        on_value: OpScalar::I64(i64::MAX),
        off_value,
        ignore_index: None,
    };
    let OpResult::Tensor(encoded) =
        Tensor::apply(OpId::OneHotFill, &[&indices], &fill(OpScalar::I64(-1)))?
    else {
        panic!("expected encoded tensor")
    };
    assert_eq!(encoded.to_vec::<i64>()?, [i64::MAX, -1, -1, i64::MAX]);
    assert!(matches!(
        Tensor::apply(OpId::OneHotFill, &[&indices], &fill(OpScalar::I32(-1))),
        Err(Error::DTypeMismatch { .. })
    ));
    Ok(())
}

#[test]
fn registered_transfers_support_empty_batches_and_preserve_alias_contracts() -> Result<()> {
    let params = OpParams::Device(Device::Cpu);
    let OpResult::List(empty) = Tensor::apply(OpId::CopyManyTo, &[], &params)? else {
        panic!("expected a list")
    };
    assert!(empty.is_empty());
    let x = Tensor::ones(3, DType::F32, &Device::Cpu)?;
    for (id, shared) in [(OpId::ToDevice, true), (OpId::CopyTo, false)] {
        let OpResult::Tensor(y) = Tensor::apply(id, &[&x], &params)? else {
            panic!("expected a tensor")
        };
        assert_eq!(x.same_storage(&y), shared);
    }
    Ok(())
}

#[test]
fn declared_identity_cases_preserve_storage() -> Result<()> {
    let empty = Tensor::zeros((0, 3), DType::F32, &Device::Cpu)?;
    let scalar = Tensor::ones((), DType::F32, &Device::Cpu)?;
    let vector = Tensor::ones(2, DType::F32, &Device::Cpu)?;
    for (id, input, params) in [
        (OpId::Affine, &empty, OpParams::Affine { mul: 3., add: 1. }),
        (OpId::Powf, &empty, OpParams::Exponent(2.)),
        (OpId::Elu, &empty, OpParams::Alpha(1.)),
        (OpId::Cumsum, &scalar, OpParams::Dim(-1)),
        (OpId::ProdAll, &scalar, OpParams::None),
        (OpId::LogSumExp, &vector, OpParams::Dims(vec![])),
        (
            OpId::MeanDims,
            &vector,
            OpParams::DimsKeep {
                dims: vec![],
                keepdim: true,
            },
        ),
    ] {
        let OpResult::Tensor(result) = Tensor::apply(id, &[input], &params)? else {
            panic!("expected tensor for {id}");
        };
        assert!(input.same_storage(&result), "{id}");
        assert_eq!(input.dims(), result.dims(), "{id}");
    }
    Ok(())
}

#[test]
fn bound_methods_validate_streams_and_preserve_draw_order() -> Result<()> {
    let weights = Tensor::ones([4, 3], DType::F32, &Device::Cpu)?;
    let mut stream = rivet_core::Generator::new(76);
    let mut reference = stream.clone();
    for id in [OpId::Square, OpId::Exp] {
        assert!(matches!(
            Tensor::apply_with_rng(id, &[&weights], &OpParams::None, &mut stream),
            Err(Error::InvalidArgument {
                reason: "unexpected generator",
                ..
            })
        ));
    }
    let OpResult::Tensor(samples) =
        Tensor::apply_with_rng(OpId::Categorical, &[&weights], &OpParams::None, &mut stream)?
    else {
        panic!("expected samples")
    };
    let expected = weights.categorical(&mut reference)?;
    assert_eq!(samples.to_vec::<i64>()?, expected.to_vec::<i64>()?);
    assert_eq!(stream.next_u64(), reference.next_u64());
    Ok(())
}

#[test]
fn registered_clamp_matches_typed_calls_on_strided_inputs() -> Result<()> {
    use rivet_core::OpScalar;
    let x = Tensor::arange(-3i32, 3, &Device::Cpu)?
        .reshape((2, 3))?
        .t()?;
    for (min, max) in [(-1, 1), (1, -1)] {
        let params = OpParams::Clamp {
            min: OpScalar::I32(min),
            max: OpScalar::I32(max),
        };
        let OpResult::Tensor(result) = Tensor::apply(OpId::Clamp, &[&x], &params)? else {
            panic!("expected tensor")
        };
        assert_eq!(result.to_vec::<i32>()?, x.clamp(min, max)?.to_vec::<i32>()?);
    }
    let mixed = OpParams::Clamp {
        min: OpScalar::I32(0),
        max: OpScalar::F32(1.),
    };
    assert!(matches!(
        Tensor::apply(OpId::Clamp, &[&x], &mixed),
        Err(Error::DTypeMismatch {
            lhs: DType::I32,
            rhs: DType::F32
        })
    ));
    Ok(())
}

#[test]
fn declaration_slots_preserve_public_order_and_name_lookup() {
    for (slot, &id) in OpId::all().iter().enumerate() {
        assert_eq!(id as usize, slot);
        assert_eq!(id.primitive().id, id);
        assert_eq!(id.name().parse::<OpId>().unwrap(), id);
        for &alias in id.primitive().aliases {
            assert_eq!(alias.parse::<OpId>().unwrap(), id);
            assert_ne!(alias, id.name());
        }
    }
    assert_eq!(OpId::Matmul as u16, 0);
    assert_eq!(OpId::LogSumExp as u16, 1);
    assert_eq!(OpId::MaxDims as u16, 362);
}

#[test]
fn exclusive_matrix_apply_checks_every_input_before_writing() -> Result<()> {
    use rivet_core::{ExclusiveOperand::Read, ExclusiveTensor};
    let a = Tensor::arange(0f64, 6., &Device::Cpu)?.reshape((2, 3))?;
    let b = a.t()?;
    let seed = Tensor::ones((2, 2), DType::F64, &Device::Cpu)?;
    let mut dst = ExclusiveTensor::copy_from_tensor(&seed)?;
    let params = OpParams::Coefficients {
        alpha: 2.,
        beta: -1.,
    };
    let id = OpId::AddmmInPlace;
    assert!(dst.apply(id, Read(&[&a]), &params).is_err());
    assert!(dst.apply(id, Read(&[&a, &a]), &params).is_err());
    assert!(dst.apply(id, Read(&[&a, &b]), &OpParams::None).is_err());
    assert!(matches!(
        dst.apply(id, Read(&[&a, &b.to_dtype(DType::F32)?]), &params),
        Err(Error::DTypeMismatch { .. })
    ));
    dst.apply(id, Read(&[&a, &b]), &params)?;
    assert_eq!(dst.into_tensor().to_vec::<f64>()?, [9., 27., 27., 99.]);
    Ok(())
}

#[test]
fn typed_products_match_apply_and_metadata() -> Result<()> {
    fn check(id: OpId, xs: &[&Tensor], direct: Tensor) -> Result<()> {
        let OpResult::Tensor(dynamic) = Tensor::apply(id, xs, &OpParams::None)? else {
            panic!("expected tensor for {id}")
        };
        let specs = xs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
        let expected = id.infer(&specs, &Default::default())?;
        assert_eq!(expected.tensors[0].concrete(), Some(direct.spec().clone()));
        assert_eq!(dynamic.spec(), direct.spec());
        assert_eq!(dynamic.to_vec::<f32>()?, direct.to_vec::<f32>()?);
        assert!(matches!(
            Tensor::apply(id, xs, &OpParams::Dim(0)),
            Err(Error::InvalidArgument {
                reason: "invalid kernel parameters",
                ..
            })
        ));
        Ok(())
    }

    let x = Tensor::arange(0f32, 6., &Device::Cpu)?;
    let a = x.reshape((2, 3))?;
    let b = a.t()?;
    let batch = a.unsqueeze(0)?;
    check(OpId::Matmul, &[&a, &b], a.matmul(&b)?)?;
    check(
        OpId::BroadcastMatmul,
        &[&batch, &b],
        batch.broadcast_matmul(&b)?,
    )?;
    check(OpId::Dot, &[&x, &x], x.dot(&x)?)?;
    check(OpId::Norm, &[&b], b.norm()?)
}

#[test]
fn typed_products_preserve_validation_errors() -> Result<()> {
    let a = Tensor::ones((2, 3), DType::F32, &Device::Cpu)?;
    let b = Tensor::ones((3, 2), DType::F64, &Device::Cpu)?;
    let i = Tensor::ones((2, 2), DType::I32, &Device::Cpu)?;
    for (id, xs, direct) in [
        (OpId::Matmul, vec![&i, &i], i.matmul(&i)),
        (OpId::Matmul, vec![&a, &a], a.matmul(&a)),
        (OpId::BroadcastMatmul, vec![&a, &b], a.broadcast_matmul(&b)),
        (OpId::Dot, vec![&a, &a], a.dot(&a)),
        (OpId::Norm, vec![&i], i.norm()),
    ] {
        let specs = xs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
        let expected = id.infer(&specs, &Default::default()).unwrap_err();
        let dynamic = Tensor::apply(id, &xs, &OpParams::None).unwrap_err();
        assert_eq!(
            format!("{:?}", direct.unwrap_err()),
            format!("{expected:?}")
        );
        assert_eq!(format!("{dynamic:?}"), format!("{expected:?}"));
    }
    Ok(())
}

#[test]
fn generated_kernels_match_apply_on_strided_inputs() -> Result<()> {
    fn check(id: OpId, xs: &[&Tensor], params: OpParams, named: Tensor) -> Result<()> {
        let OpResult::Tensor(dynamic) = Tensor::apply(id, xs, &params)? else {
            panic!("expected tensor for {id}");
        };
        let specs = xs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
        let inferred = id.infer(&specs, &params.infer_options())?;
        assert_eq!(
            inferred.tensors[0].concrete(),
            Some(named.spec().clone()),
            "{id}"
        );
        assert_eq!(dynamic.spec(), named.spec(), "{id}");
        assert_eq!(
            dynamic.to_dtype(DType::F64)?.to_vec::<f64>()?,
            named.to_dtype(DType::F64)?.to_vec::<f64>()?,
            "{id}"
        );
        Ok(())
    }

    let v = Tensor::arange(1f32, 7., &Device::Cpu)?;
    let x = v.reshape((2, 3))?.t()?;
    let row = Tensor::arange(1f32, 3., &Device::Cpu)?;
    let col = Tensor::arange(1f32, 4., &Device::Cpu)?.unsqueeze(1)?;
    check(OpId::Exp, &[&x], OpParams::None, x.exp()?)?;
    check(OpId::Add, &[&x, &x], OpParams::None, x.add(&x)?)?;
    check(OpId::Hypot, &[&col, &row], OpParams::None, col.hypot(&row)?)?;
    check(OpId::Gt, &[&col, &row], OpParams::None, col.gt(&row)?)?;
    check(OpId::SumAll, &[&x], OpParams::None, x.sum_all()?)?;
    check(
        OpId::ArgMaxKeepdim,
        &[&x],
        OpParams::Dim(-1),
        x.argmax_keepdim(1)?,
    )?;
    check(OpId::NormL1, &[&x], OpParams::None, x.norm_l1()?)?;
    check(OpId::Outer, &[&v, &row], OpParams::None, v.outer(&row)?)?;
    Ok(())
}

#[test]
fn generated_adapters_reject_invalid_calls_before_execution() -> Result<()> {
    let x = Tensor::ones((2, 3), DType::F32, &Device::Cpu)?;
    let y = Tensor::ones(3, DType::I32, &Device::Cpu)?;
    assert!(matches!(x.add(&y), Err(Error::ShapeMismatchBinary { .. })));
    assert!(matches!(x.gt(&y), Err(Error::DTypeMismatch { .. })));
    assert!(matches!(y.exp(), Err(Error::UnsupportedDTypeForOp { .. })));
    assert!(matches!(
        x.outer(&x),
        Err(Error::InvalidArgument { op: "outer", .. })
    ));
    for (id, params) in [
        (OpId::Exp, OpParams::Dim(0)),
        (OpId::Sum, OpParams::None),
        (OpId::SumAll, OpParams::Dim(0)),
    ] {
        assert!(matches!(
            Tensor::apply(id, &[&x], &params),
            Err(Error::InvalidArgument {
                reason: "incompatible operation parameters",
                ..
            })
        ));
    }
    Ok(())
}

#[test]
fn typed_axis_and_reduction_match_dynamic_execution() -> Result<()> {
    let x = Tensor::arange(1f32, 7., &Device::Cpu)?
        .reshape((2, 3))?
        .t()?;
    let mask = Tensor::ones((3, 2), DType::U8, &Device::Cpu)?;
    let OpResult::Tensor(dynamic) =
        Tensor::apply(OpId::MaskedSoftmax, &[&x, &mask], &OpParams::Dim(-1))?
    else {
        panic!("expected tensor")
    };
    assert_eq!(
        dynamic.to_vec::<f32>()?,
        x.masked_softmax(&mask, 1)?.to_vec::<f32>()?
    );
    let dims = [-1, -1];
    let OpResult::Tensor(dynamic) = Tensor::apply(
        OpId::LogSumExpDims,
        &[&x],
        &OpParams::DimsKeep {
            dims: dims.to_vec(),
            keepdim: true,
        },
    )?
    else {
        panic!("expected tensor")
    };
    let named = x.log_sum_exp_dims(&dims, true)?;
    assert_eq!(dynamic.dims(), named.dims());
    assert_eq!(dynamic.to_vec::<f32>()?, named.to_vec::<f32>()?);
    assert!(Tensor::apply(OpId::MaskedSoftmax, &[&x, &mask], &OpParams::None).is_err());
    Ok(())
}

#[test]
fn primitive_boundaries_preserve_logical_calls() -> Result<()> {
    use rivet_core::{ExclusiveOperand, ExclusiveTensor, Primitive};
    let (output, ids) = Primitive::record(|| -> Result<_> {
        let x = Tensor::ones((2, 3), DType::F32, &Device::Cpu)?;
        let y = x.mul(&x)?.square()?.transpose(0, 1)?;
        let mut dest = ExclusiveTensor::copy_from_tensor(&y)?;
        let mut peer = ExclusiveTensor::copy_from_tensor(&y)?;
        OpId::Swap.primitive().bind_exclusive(
            &mut dest,
            ExclusiveOperand::Write(&mut peer),
            &OpParams::None,
        )?;
        Tensor::apply(OpId::Square, &[&y], &OpParams::None)
    });
    let OpResult::Tensor(t) = output? else {
        panic!("expected tensor")
    };
    assert_eq!(t.dims(), &[3, 2]);
    assert_eq!(
        ids,
        [
            OpId::Ones,
            OpId::Mul,
            OpId::Square,
            OpId::Transpose,
            OpId::CopyTo,
            OpId::CopyTo,
            OpId::Swap,
            OpId::Square
        ]
    );
    Ok(())
}

#[test]
fn nested_recordings_restore_after_unwinding() -> Result<()> {
    use rivet_core::Primitive;
    let x = Tensor::ones((2, 3), DType::F32, &Device::Cpu)?;
    let (output, ids) = Primitive::record(|| {
        assert!(std::panic::catch_unwind(|| Primitive::record(|| panic!("stop"))).is_err());
        let (_, inner) = Primitive::record(|| x.square());
        assert_eq!(inner, [OpId::Square]);
        assert!(x.transpose(0, 3).is_err());
        x.mul(&x)
    });
    output?;
    assert_eq!(ids, [OpId::Transpose, OpId::Mul]);
    Ok(())
}

#[test]
fn typed_bind_preserves_outputs_and_dispatches_before_validation() -> Result<()> {
    use rivet_core::{Primitive, PrimitiveOp, bind, primitives};

    fn unary<'a, O: PrimitiveOp<[&'a Tensor; 1], (), Output = Tensor>>(
        op: O,
        x: &'a Tensor,
    ) -> Result<Tensor> {
        bind(op, [x], ())
    }

    let x = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?;
    let (output, calls) = Primitive::record(|| -> Result<_> {
        let squared = unary(primitives::Square, &x)?;
        let product = bind(primitives::Mul, [&x, &x], ())?;
        assert_eq!(squared.to_vec::<f32>()?, product.to_vec::<f32>()?);
        let view = bind(primitives::Transpose, [&product], (0, 1))?;
        assert!(view.same_storage(&product));
        assert!(bind(primitives::Transpose, [&view], (0, 2)).is_err());
        bind(primitives::Sum, [&view], 0)
    });
    assert_eq!(output?.to_vec::<f32>()?, [5., 25.]);
    assert_eq!(
        calls,
        [
            OpId::Square,
            OpId::Mul,
            OpId::Transpose,
            OpId::Transpose,
            OpId::Sum
        ]
    );
    Ok(())
}

#[test]
fn typed_bind_consumes_state_once() -> Result<()> {
    use rivet_core::{ExclusiveTensor, Generator, Primitive, bind, primitives};
    let mut rng = Generator::new(123);
    let mut reference = rng.clone();
    let mut a = ExclusiveTensor::copy_from_tensor(&Tensor::ones(2, DType::F32, &Device::Cpu)?)?;
    let mut b = ExclusiveTensor::copy_from_tensor(&Tensor::zeros(2, DType::F32, &Device::Cpu)?)?;
    let (output, calls) = Primitive::record(|| -> Result<_> {
        bind(primitives::Swap, (&mut a, &mut b), ())?;
        bind(
            primitives::Rand,
            (),
            (2, DType::F32, &Device::Cpu, &mut rng),
        )
    });
    assert_eq!(calls, [OpId::Swap, OpId::Rand]);
    assert_eq!(a.into_tensor().to_vec::<f32>()?, [0., 0.]);
    assert_eq!(b.into_tensor().to_vec::<f32>()?, [1., 1.]);
    let expected = Tensor::rand(2, DType::F32, &Device::Cpu, &mut reference)?;
    assert_eq!(output?.to_vec::<f32>()?, expected.to_vec::<f32>()?);
    assert_eq!(rng.next_u64(), reference.next_u64());
    Ok(())
}

#[test]
fn bind_consults_transform_before_eager_and_recovers_from_panic() {
    use rivet_core::{Primitive, PrimitiveId, PrimitiveOp, bind};
    use std::cell::Cell;

    struct Probe<'a>(&'a Cell<bool>);
    impl PrimitiveId for Probe<'_> {
        fn id(&self) -> OpId {
            self.0.set(true);
            OpId::Square
        }
    }
    impl PrimitiveOp<(), bool> for Probe<'_> {
        type Output = bool;
        fn eager(self, (): (), panic_after_dispatch: bool) -> Result<bool> {
            if panic_after_dispatch {
                panic!("unwind eager");
            }
            Ok(self.0.get())
        }
    }
    let observed = Cell::new(false);
    assert!(matches!(bind(Probe(&observed), (), false), Ok(false)));
    let (output, calls) = Primitive::record(|| {
        let failed = std::panic::catch_unwind(|| bind(Probe(&Cell::new(false)), (), true));
        assert!(failed.is_err());
        bind(Probe(&observed), (), false)
    });
    assert!(matches!(output, Ok(true)));
    assert_eq!(calls, [OpId::Square, OpId::Square]);
}
