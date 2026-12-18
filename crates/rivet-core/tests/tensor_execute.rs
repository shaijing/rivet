use rivet_core::{DType, Device, OpId, Result, Tensor};

#[test]
fn typed_calls_preserve_layout_precision_and_ownership() -> Result<()> {
    use rivet_core::{bind, primitives};
    let x = Tensor::arange(0i64, 6, &Device::Cpu)?
        .reshape((2, 3))?
        .t()?;
    let n = (1i64 << 54) + 1;
    let sum = bind(primitives::AddScalar, [&x], n)?;
    assert_eq!(sum.to_vec::<i64>()?, [n, n + 3, n + 1, n + 4, n + 2, n + 5]);
    let (v, i) = bind(primitives::TopKWithIndices, [&x], (1, 1, true, true))?;
    assert_eq!(v.to_vec::<i64>()?, [3, 4, 5]);
    assert_eq!(i.to_vec::<i64>()?, [1, 1, 1]);
    assert!(Tensor::copy_many_to(&[], &Device::Cpu)?.is_empty());
    assert!(!x.copy()?.same_storage(&x));
    assert!(x.sum_dims(&[], false)?.same_storage(&x));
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
fn exclusive_matrix_checks_every_input_before_writing() -> Result<()> {
    let a = Tensor::ones((2, 2), DType::F64, &Device::Cpu)?;
    let mut dest = rivet_core::ExclusiveTensor::copy_from_tensor(&a)?;
    assert!(dest.addmm(&a, &a.to_dtype(DType::F32)?, 1., 1.).is_err());
    assert!(dest.addmm(&a, &a.unsqueeze(0)?, 1., 1.).is_err());
    dest.addmm(&a, &a, 1., 1.)?;
    assert_eq!(dest.into_tensor().to_vec::<f64>()?, [3.; 4]);
    Ok(())
}

#[test]
fn typed_products_match_metadata() -> Result<()> {
    fn check(id: OpId, xs: &[&Tensor], direct: Tensor) -> Result<()> {
        let specs = xs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
        let expected = id.infer(&specs, &Default::default())?;
        assert_eq!(expected.tensors[0].concrete(), Some(direct.spec().clone()));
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
        assert_eq!(
            format!("{:?}", direct.unwrap_err()),
            format!("{expected:?}")
        );
    }
    Ok(())
}

#[test]
fn primitive_boundaries_preserve_logical_calls() -> Result<()> {
    use rivet_core::{ExclusiveTensor, Primitive};
    let (output, ids) = Primitive::record(|| -> Result<_> {
        let x = Tensor::ones((2, 3), DType::F32, &Device::Cpu)?;
        let y = x.mul(&x)?.square()?.transpose(0, 1)?;
        let mut dest = ExclusiveTensor::copy_from_tensor(&y)?;
        let mut peer = ExclusiveTensor::copy_from_tensor(&y)?;
        dest.swap(&mut peer)?;
        y.square()
    });
    let t = output?;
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

#[test]
fn named_strided_pointwise_and_broadcast_calls() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?
        .reshape((2, 3))?
        .t()?;
    let y = Tensor::ones(2, DType::I32, &Device::Cpu)?;
    assert_eq!(x.neg()?.to_vec::<i32>()?, [0, -3, -1, -4, -2, -5]);
    assert_eq!(x.clamp(1, 4)?.to_vec::<i32>()?, [1, 3, 1, 4, 2, 4]);
    assert_eq!(x.broadcast_add(&y)?.to_vec::<i32>()?, [1, 4, 2, 5, 3, 6]);
    let mask = x.gt_scalar(0i32)?;
    let indices = mask.nonzero()?;
    assert_eq!(indices.len(), 2);
    assert_eq!(indices[0].dims(), [5]);
    assert_eq!(x.gt_scalar(5i32)?.argwhere()?.dims(), [0, 2]);
    Ok(())
}

#[test]
fn named_reductions_resolve_signed_axes_and_preserve_empty_selections() -> Result<()> {
    let x = Tensor::arange(0i32, 24, &Device::Cpu)?
        .reshape([2, 3, 4])?
        .permute(&[1, 0, 2])?;
    for (reduce, expected) in [
        (
            Tensor::sum_dims as fn(&Tensor, &[isize], bool) -> Result<Tensor>,
            [66, 210],
        ),
        (Tensor::min_dims, [0, 12]),
        (Tensor::max_dims, [11, 23]),
    ] {
        let y = reduce(&x, &[-1, 0], true)?;
        assert_eq!(y.dims(), [1, 2, 1]);
        assert_eq!(y.to_vec::<i32>()?, expected);
        assert!(reduce(&x, &[], true)?.same_storage(&x));
        assert!(matches!(
            reduce(&x, &[0, -3], true),
            Err(rivet_core::Error::DuplicateAxis { .. })
        ));
    }
    Ok(())
}

#[test]
fn named_structured_calls_preserve_layout_and_parameters() -> Result<()> {
    use rivet_core::{FftNorm, Pool2dOptions};
    let x = Tensor::arange(0f32, 6., &Device::Cpu)?.reshape((2, 3))?;
    let seed = Tensor::ones((2, 2), DType::F32, &Device::Cpu)?;
    let out = seed.addmm(&x, &x.t()?, 2., -1.)?;
    assert_eq!(out.to_vec::<f32>()?, [9., 27., 27., 99.]);
    let x = Tensor::ones((2, 5), DType::F32, &Device::Cpu)?;
    let y = x.rfft(-1, Some(5), FftNorm::Backward)?;
    assert_eq!(y.dims(), [2, 3, 2]);
    let z = y.irfft(-1, Some(5), FftNorm::Backward)?;
    assert!(z.to_vec::<f32>()?.iter().all(|v| (v - 1.).abs() < 1e-5));
    let pool = x.unsqueeze(0)?.max_pool2d(Pool2dOptions::new([2, 2]))?;
    assert_eq!(pool.dims(), [1, 1, 2]);
    Ok(())
}

#[test]
fn named_factories_and_fills_preserve_integer_precision() -> Result<()> {
    let start = (1i64 << 54) + 1;
    let y = Tensor::linspace(start, start + 4, 3, true, &Device::Cpu)?;
    assert_eq!(y.to_vec::<i64>()?, [start, start + 2, start + 4]);
    let labels = Tensor::arange(0i64, 2, &Device::Cpu)?;
    let encoded = labels.one_hot_fill(2, -1, i64::MAX, -1, None)?;
    assert_eq!(encoded.to_vec::<i64>()?, [i64::MAX, -1, -1, i64::MAX]);
    Ok(())
}

#[test]
fn named_identity_cases_preserve_storage() -> Result<()> {
    let empty = Tensor::zeros((0, 3), DType::F32, &Device::Cpu)?;
    let scalar = Tensor::ones((), DType::F32, &Device::Cpu)?;
    let vector = Tensor::ones(2, DType::F32, &Device::Cpu)?;
    for (input, result) in [
        (&empty, empty.affine(3., 1.)?),
        (&empty, empty.powf(2.)?),
        (&empty, empty.elu(1.)?),
        (&scalar, scalar.cumsum(0)?),
        (&scalar, scalar.prod_all()?),
        (&vector, vector.log_sum_exp(&[])?),
        (&vector, vector.mean_dims(&[], true)?),
        (&vector, vector.to_device(&Device::Cpu)?),
    ] {
        assert_eq!(input.dims(), result.dims());
        assert!(input.same_storage(&result));
    }
    assert!(!vector.same_storage(&vector.copy_to(&Device::Cpu)?));
    Ok(())
}
