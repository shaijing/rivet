//! Shared public Tensor contract. Add a device fixture at the bottom to run
//! the same value, layout and error checks on a new backend.
use rivet_core::backend::{BackendDevice, BackendStorage};
use rivet_core::tensor::ops::{OpId, PadMode};
use rivet_core::{DType, Device, Error, Layout, Result, Tensor};

const DTYPES: [DType; 9] = [
    DType::U8,
    DType::U32,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
];

fn close(actual: &Tensor, expected: &[f64]) -> Result<()> {
    let tolerance = match actual.dtype() {
        DType::BF16 => 1e-2,
        DType::F16 => 1e-3,
        DType::F32 => 1e-6,
        DType::F64 => 1e-12,
        _ => 0.0,
    };
    let values = actual.to_dtype(DType::F64)?.to_vec::<f64>()?;
    assert_eq!(values.len(), expected.len());
    for (&v, &e) in values.iter().zip(expected) {
        let matches = if e.is_nan() {
            v.is_nan()
        } else if e.is_infinite() {
            v == e
        } else {
            (v - e).abs() <= tolerance * (1.0 + e.abs())
        };
        assert!(matches, "{:?}: got {v}, expected {e}", actual.dtype());
    }
    Ok(())
}

fn views_and_copies(device: &Device) -> Result<()> {
    for dtype in DTYPES {
        for op in [
            OpId::Copy,
            OpId::Cast,
            OpId::IndexSelect,
            OpId::Sum,
            OpId::Pad,
            OpId::MaskFill,
        ] {
            assert!(device.supports(op, dtype), "{op:?} {dtype:?}");
        }
        let x = Tensor::arange(0u8, 12, device)?
            .reshape((3, 4))?
            .to_dtype(dtype)?;
        let view = x.narrow(1, 1, 2)?.t()?;
        assert_eq!(view.stride(), &[1, 4]);
        assert_eq!(view.layout().start_offset(), 1);
        assert!(view.same_storage(&x));
        assert!(view.to_device(device)?.same_storage(&x));
        assert!(view.to_dtype(dtype)?.same_storage(&x));
        let copy = view.copy_to(device)?;
        copy.synchronize()?;
        assert!(copy.is_contiguous() && !copy.same_storage(&x));
        assert_eq!(copy.device(), device);
        assert_eq!(copy.dtype(), dtype);
        assert_eq!(copy.storage_bytes(), 6 * dtype.size_in_bytes());
        close(&copy, &[1., 5., 9., 2., 6., 10.])?;
        let ids = Tensor::from_slice(&[2i64, 0, 2], 3, device)?;
        close(&view.index_select(&ids, 1)?, &[9., 1., 9., 10., 2., 10.])?;
        close(&view.sum(1)?, &[15., 18.])?;
        close(
            &view.pad(&[(1, 0)], PadMode::Reflect)?,
            &[5., 1., 5., 9., 6., 2., 6., 10.],
        )?;
        let repeated = view.get(0)?.broadcast_as((2, 3))?;
        close(&repeated.copy_to(device)?, &[1., 5., 9., 1., 5., 9.])?;
    }
    device.synchronize()
}

fn products_and_capabilities(device: &Device) -> Result<()> {
    for dtype in DTYPES {
        let x = Tensor::from_slice(&[1u8, 2, 3, 4, 5, 6], (2, 3), device)?.to_dtype(dtype)?;
        let product = x.matmul(&x.t()?);
        let logs = x.log_sum_exp(&[1]);
        assert_eq!(device.supports(OpId::Matmul, dtype), product.is_ok());
        assert_eq!(device.supports(OpId::LogSumExp, dtype), logs.is_ok());
        if dtype.is_float() {
            close(&product?, &[14., 32., 32., 77.])?;
            let base = (1f64.exp() + 2f64.exp() + 3f64.exp()).ln();
            close(&logs?, &[base, base + 3.])?;
            let a =
                Tensor::from_slice(&[0.1f64, 0.2, 0.3, 0.4], (2, 2), device)?.to_dtype(dtype)?;
            close(
                &a.broadcast_as((2, 2, 2))?.broadcast_matmul(&a.t()?)?,
                &[0.05, 0.11, 0.11, 0.25, 0.05, 0.11, 0.11, 0.25],
            )?;
        } else {
            assert!(matches!(product, Err(Error::UnsupportedMatmulDType { .. })));
            assert!(matches!(logs, Err(Error::UnsupportedDTypeForOp { .. })));
        }
    }
    Ok(())
}

fn special_reductions(device: &Device) -> Result<()> {
    for dtype in DTYPES {
        let empty = Tensor::zeros((2, 0), dtype, device)?;
        close(&empty.sum(1)?, &[0., 0.])?;
        close(&empty.sum_all()?, &[0.])?;
        for result in [
            empty.mean(1),
            empty.min(1),
            empty.max(1),
            empty.argmin(1),
            empty.argmax(1),
        ] {
            assert!(matches!(result, Err(Error::EmptyReduction { .. })));
        }
        if dtype.is_float() {
            let (nan, inf) = (f64::NAN, f64::INFINITY);
            let x = Tensor::from_slice(&[inf, 1., -inf, -inf, nan, 2.], (3, 2), device)?
                .to_dtype(dtype)?;
            close(&x.sum(1)?, &[inf, -inf, nan])?;
            close(&x.min(1)?, &[1., -inf, nan])?;
            close(&x.max(1)?, &[inf, -inf, nan])?;
            close(&x.log_sum_exp(&[1])?, &[inf, -inf, nan])?;
            assert!(matches!(
                empty.log_sum_exp(&[1]),
                Err(Error::EmptyReduction { .. })
            ));
        }
    }
    Ok(())
}

fn preprocessing(device: &Device) -> Result<()> {
    for dtype in DTYPES {
        let x = Tensor::arange(0u8, 6, device)?
            .reshape([2, 3])?
            .to_dtype(dtype)?
            .t()?;
        assert_eq!(device.supports(OpId::Log1p, dtype), x.log1p().is_ok());
        assert_eq!(device.supports(OpId::OneHot, dtype), x.one_hot(6).is_ok());
        assert_eq!(device.supports(OpId::Any, dtype), x.any().is_ok());
        let mask = x.gt(&x.zeros_like()?)?;
        assert_eq!(mask.dtype(), DType::U8);
        assert!(mask.any()?.to_bool()?);
        assert!(!mask.all()?.to_bool()?);
        close(&x.mask_select(&mask)?, &[3., 1., 4., 2., 5.])?;
        close(&x.square()?, &[0., 9., 1., 16., 4., 25.])?;
        close(&x.prod_dims(&[-1], false)?, &[0., 4., 10.])?;
        let (values, positions) = x.cummax(1)?;
        close(&values, &[0., 3., 1., 4., 2., 5.])?;
        assert_eq!(positions.to_vec::<i64>()?, [0, 1, 0, 1, 0, 1]);
        let (var, mean) = x.var_mean_dims(&[0, -1], true, 0)?;
        assert_eq!(var.dims(), &[1, 1]);
        close(&var, &[if dtype.is_float() { 35. / 12. } else { 2. }])?;
        close(&mean, &[if dtype.is_float() { 2.5 } else { 2. }])?;
        if dtype.is_float() {
            close(&x.log1p()?.expm1()?, &[0., 3., 1., 4., 2., 5.])?;
        }
    }
    Ok(())
}

fn selection_and_sampling(device: &Device) -> Result<()> {
    use rivet_core::{Generator, PaddingSide};
    for dtype in DTYPES {
        let x = Tensor::from_slice(&[1u8, 3, 3, 2, 0, 1], [2, 3], device)?.to_dtype(dtype)?;
        let (values, indices) = x.topk_with_indices(2, 1, true, true)?;
        assert!(device.supports(OpId::TopK, dtype));
        assert_eq!(indices.to_vec::<i64>()?, [1, 2, 0, 2]);
        close(&values, &[3., 3., 2., 1.])?;
        close(&x.gather(&indices, 1)?, &[3., 3., 2., 1.])?;
        let coords = Tensor::from_slice(&[0i64, 1, 1, 2], [2, 2], device)?;
        close(&x.gather_nd(&coords)?, &[3., 1.])?;
        let lengths = Tensor::from_slice(&[2i64, 0], 2, device)?;
        let mask = lengths.lengths_to_mask(Some(3), PaddingSide::Right)?;
        close(&x.masked_sum(&mask, Some(&[-1]), false)?, &[4., 0.])?;
        let mut rng = Generator::new(100);
        assert_eq!(device.supports(OpId::Softmax, dtype), x.softmax(1).is_ok());
        assert_eq!(
            device.supports(OpId::Rand, dtype),
            x.rand_like(&mut rng).is_ok()
        );
        assert_eq!(
            device.supports(OpId::BitwiseNot, dtype),
            x.bitwise_not().is_ok()
        );
        if dtype.is_float() {
            close(&x.masked_softmax(&mask, 1)?.sum(1)?, &[1., 0.])?;
        }
    }
    Ok(())
}

macro_rules! tensor_contract {
    ($module:ident, $device:expr) => {
        mod $module {
            use super::*;
            #[test]
            fn views_and_copies() -> Result<()> {
                super::views_and_copies(&$device)
            }
            #[test]
            fn products_and_capabilities() -> Result<()> {
                super::products_and_capabilities(&$device)
            }
            #[test]
            fn selection_and_sampling() -> Result<()> {
                super::selection_and_sampling(&$device)
            }
            #[test]
            fn preprocessing() -> Result<()> {
                super::preprocessing(&$device)
            }
            #[test]
            fn special_reductions() -> Result<()> {
                super::special_reductions(&$device)
            }
        }
    };
}
tensor_contract!(cpu, Device::Cpu);

#[test]
fn cpu_storage_copy_preserves_large_integers_and_rejects_invalid_spans() -> Result<()> {
    use rivet_core::{CpuDevice, CpuStorageRef};
    let value = (1i64 << 53) + 1;
    let storage = CpuDevice.storage_from_slice(&[0, value, 2, i64::MAX])?;
    let layout = Layout::new(2.into(), vec![2], 1)?;
    for copy in [
        storage.copy_to(layout.as_ref(), &CpuDevice)?,
        BackendStorage::to_dtype(&storage, layout.as_ref(), DType::I64)?,
    ] {
        let CpuStorageRef::I64(values) = copy.as_ref() else {
            panic!("wrong dtype")
        };
        assert_eq!(values, &[value, i64::MAX]);
    }
    let bad = Layout::contiguous_with_offset(2, 3);
    assert!(matches!(
        storage.copy_to(bad.as_ref(), &CpuDevice),
        Err(Error::StorageOutOfBounds)
    ));
    assert!(matches!(
        storage.try_clone(bad.as_ref()),
        Err(Error::StorageOutOfBounds)
    ));
    assert!(matches!(
        "unknown".parse::<OpId>(),
        Err(Error::UnknownOpId(_))
    ));
    Ok(())
}

#[test]
fn operation_schemas_cover_primary_signatures() {
    use rivet_core::{OpArity, OpFamily, OpKind, OpOutput};
    let add = OpId::Add.definition();
    assert_eq!(add.family, OpFamily::Elementwise);
    assert_eq!(add.kind, OpKind::Kernel);
    assert_eq!(add.schema.inputs, OpArity::Fixed(2));
    assert_eq!(OpId::Zeros.definition().schema.inputs, OpArity::Fixed(0));
    assert_eq!(
        OpId::LayerNorm.definition().schema.inputs,
        OpArity::Range(1, 3)
    );
    assert_eq!(OpId::Cat.definition().schema.inputs, OpArity::Variadic(1));
    assert_eq!(
        OpId::QuantizeDynamic.definition().schema.output,
        OpOutput::Triple
    );
    assert_eq!(OpId::Swap.definition().schema.inputs, OpArity::Fixed(2));
    assert_eq!(OpId::Transpose.definition().kind, OpKind::View);
    assert_eq!(OpId::Square.definition().kind, OpKind::Composite);
    assert_eq!(OpId::ToDevice.definition().kind, OpKind::Transfer);
    assert_eq!(OpId::Zeros.definition().kind, OpKind::Factory);
    assert_eq!(OpId::Conv2d.definition().schema.parameters, &["options"]);
}

#[test]
fn operation_registry_round_trips() -> Result<()> {
    use rivet_core::tensor::ops::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
    let mut names = std::collections::HashSet::new();
    for (&op, def) in OpId::all().iter().zip(&rivet_core::OP_DEFS) {
        assert_eq!(op, def.id);
        assert!(std::ptr::eq(op.definition(), def));
        assert!(!def.family.name().is_empty());
        let (min, max) = def.schema.inputs.bounds();
        assert!(def.schema.inputs.accepts(min), "{op}");
        assert_eq!(
            def.kind == rivet_core::OpKind::InPlace,
            def.schema.output == rivet_core::OpOutput::Unit,
            "{op}"
        );
        if let Some(max) = max {
            assert!(def.schema.inputs.accepts(max), "{op}");
            assert!(!def.schema.inputs.accepts(max + 1), "{op}");
        }
        let mut parameters = std::collections::HashSet::new();
        for &key in def.schema.parameters {
            assert!(!key.is_empty() && parameters.insert(key), "{op}: {key}");
        }
        assert_ne!(def.can_apply(), def.can_apply_exclusive(), "{op}");
        assert_eq!(
            def.can_apply_exclusive(),
            def.kind == rivet_core::OpKind::InPlace,
            "{op}"
        );
        assert!(!def.method.is_empty());
        assert!(names.insert(op.name()), "duplicate {op}");
        assert_eq!(op.name().parse::<OpId>()?, op);
        assert_eq!(op.to_string(), op.name());
    }
    assert_eq!(OpId::from(BinaryOp::Add), OpId::Add);
    assert_eq!(OpId::from(CmpOp::Eq), OpId::Eq);
    assert_eq!(OpId::from(UnaryOp::Abs), OpId::Abs);
    assert_eq!(OpId::from(ReduceOp::ArgMax), OpId::ArgMax);
    Ok(())
}

#[test]
fn cpu_registry_matches_execution() -> Result<()> {
    let device = Device::Cpu;
    let entries: Vec<_> = device.op_registry(None).collect();
    assert_eq!(entries.len(), rivet_core::OP_DEFS.len());
    for (entry, def) in entries.iter().zip(&rivet_core::OP_DEFS) {
        assert!(std::ptr::eq(entry.definition, def));
        assert_eq!(entry.supported_dtypes, device.supported_dtypes(def.id));
        assert_eq!(
            def.uses_kernel_dispatch(),
            entry.kernel.is_some(),
            "{}",
            def.name
        );
        if let Some(kernel) = entry.kernel {
            assert!(kernel.function_bound, "{}", def.name);
            assert_eq!(
                *kernel,
                rivet_core::KernelDef::new(def.id, entry.supported_dtypes, kernel.signature)
            );
            assert_eq!(kernel.id, def.id);
            assert_eq!(kernel.dtypes, entry.supported_dtypes);
        }
    }
    for dtype in DTYPES {
        assert!(
            device
                .op_registry(Some(dtype))
                .map(|info| info.definition.id)
                .eq(device.supported_ops(dtype))
        );
        let x = Tensor::ones((2, 2), dtype, &device)?;
        let supported: Vec<_> = device.supported_ops(dtype).collect();
        for (op, result) in [
            (OpId::Add, x.add(&x)),
            (OpId::Sub, x.sub(&x)),
            (OpId::Mul, x.mul(&x)),
            (OpId::Div, x.div(&x)),
            (OpId::Neg, x.neg()),
            (OpId::Abs, x.abs()),
            (OpId::Eq, x.eq(&x)),
            (OpId::ArgMax, x.argmax(1)),
            (OpId::ArgMin, x.argmin(1)),
            (OpId::Addmm, x.addmm(&x, &x, 1., 1.)),
            (OpId::BroadcastMatmul, x.broadcast_matmul(&x)),
        ] {
            assert_eq!(supported.contains(&op), result.is_ok(), "{op} {dtype:?}");
        }
    }
    Ok(())
}

#[test]
fn frontend_layout_validates_element_offsets() -> Result<()> {
    use rivet_core::tensor::{Layout, Shape, TensorElement, WithDType};
    fn dtype_of<T: WithDType>() -> DType {
        T::DTYPE
    }
    fn round_trip<T: TensorElement>(value: T) -> Result<T> {
        Tensor::from_slice(&[value], (), &Device::Cpu)?.to_scalar()
    }
    assert_eq!(dtype_of::<i64>(), DType::I64);
    assert_eq!(round_trip(i64::MAX)?, i64::MAX);
    let view = Layout::new(Shape::from([2, 3]), vec![4, 0], 2)?;
    view.as_ref().validate_for_storage(7)?;
    assert!(matches!(
        view.as_ref().validate_for_storage(6),
        Err(Error::StorageOutOfBounds)
    ));
    Layout::new(Shape::from([0]), vec![1], 99)?
        .as_ref()
        .validate_for_storage(0)?;
    Ok(())
}

#[test]
fn native_kernel_registry_and_capabilities_agree() {
    use rivet_core::{CPU_KERNELS, CpuDevice, OpKind};

    let cpu = Device::Cpu;
    assert!(cpu.kernels().eq(CPU_KERNELS.iter().flatten()));
    for &id in OpId::ALL {
        let kernel = cpu.kernel(id);
        assert_eq!(kernel, CpuDevice.kernel(id));
        assert_eq!(
            kernel.is_none(),
            matches!(id.definition().kind, OpKind::View | OpKind::Composite),
            "{id}"
        );
        let types = cpu.supported_dtypes(id);
        assert!(!types.is_empty(), "{id}");
        assert_eq!(types, CpuDevice.supported_dtypes(id));
        if let Some(k) = kernel {
            assert_eq!(k.id, id);
            assert_eq!(k.dtypes, types);
            assert!(std::ptr::eq(
                k,
                CPU_KERNELS[id as usize].as_ref().expect("registered")
            ));
        }
        for dtype in DTYPES {
            let enabled = types.contains(&dtype);
            assert_eq!(cpu.supports(id, dtype), enabled, "{id} {dtype:?}");
            assert_eq!(CpuDevice.supports(id, dtype), enabled);
            if let Some(k) = kernel {
                assert_eq!(k.supports(dtype), enabled);
            }
        }
    }
    assert_eq!(cpu.supported_dtypes(OpId::Swap), &[DType::F32, DType::F64]);
    assert_eq!(cpu.supported_dtypes(OpId::LogicalAnd), &[DType::U8]);
    assert_eq!(
        cpu.supported_dtypes(OpId::BroadcastMatmul),
        cpu.supported_dtypes(OpId::Matmul)
    );
    assert!(cpu.kernel(OpId::Transpose).is_none());
    assert!(cpu.supports(OpId::Transpose, DType::I64));
}
