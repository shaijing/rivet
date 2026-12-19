use rivet_core::{
    AdvancedIndex, DType, Device, Error, ExclusiveTensor, Generator, OpId, Result, Tensor,
    TransformContext as Context,
    TransformKind::{Jvp, Vmap},
    bind, primitives,
};

#[test]
fn tracer_wraps_a_view_without_copying_or_changing_its_spec() -> Result<()> {
    let x = Tensor::arange(0f32, 8., &Device::Cpu)?
        .reshape((2, 4))?
        .t()?
        .narrow(0, 1, 2)?;
    assert!(!x.is_tracer());
    assert_eq!(x.primal()?.id(), x.id());
    assert!(matches!(x.as_tracer(), Err(Error::NoTransformScope)));
    Context::scope(Jvp, || -> Result<()> {
        let t = x.as_tracer()?;
        assert!(t.is_tracer());
        assert_ne!(t.id(), x.id());
        assert_eq!(t.trace_frame(), Context::current());
        assert_eq!(t.id(), t.as_tracer()?.id());
        assert_eq!(t.spec(), x.spec());
        assert_eq!(t.stride()?, x.stride()?);
        assert_eq!(t.layout()?.start_offset(), x.layout()?.start_offset());
        assert!(t.same_storage(&x));
        assert_eq!(t.primal()?.id(), x.id());
        assert_eq!(t.primal()?.to_vec::<f32>()?, [1., 5., 2., 6.]);
        let spec = OpId::Square.infer(&[t.spec().clone()], &Default::default())?;
        assert_eq!(spec.tensors[0].concrete().as_ref(), Some(x.spec()));
        Ok(())
    })
}

#[test]
fn nested_tracers_unwrap_one_frame_at_a_time() -> Result<()> {
    let x = Tensor::ones(2, DType::F32, &Device::Cpu)?;
    Context::scope(Jvp, || -> Result<()> {
        let outer = x.as_tracer()?;
        let inner = Context::scope(Jvp, || -> Result<Tensor> {
            assert_eq!(outer.primal()?.id(), outer.id());
            let inner = outer.as_tracer()?;
            assert_ne!(outer.trace_frame(), inner.trace_frame());
            assert_eq!(inner.primal()?.id(), outer.id());
            Context::with_parent(|| -> Result<()> {
                assert_eq!(outer.primal()?.id(), x.id());
                assert!(matches!(inner.primal(), Err(Error::InactiveTracer(_))));
                Ok(())
            })?;
            Ok(inner)
        })?;
        assert!(matches!(inner.primal(), Err(Error::InactiveTracer(_))));
        assert_eq!(outer.primal()?.id(), x.id());
        Ok(())
    })
}

#[test]
fn escaped_tracers_cannot_be_reused_in_another_scope_or_thread() -> Result<()> {
    let x = Tensor::ones(2, DType::F32, &Device::Cpu)?;
    let t = Context::scope(Vmap, || -> Result<Tensor> {
        let t = x.as_tracer()?;
        std::thread::scope(|scope| {
            scope
                .spawn(|| assert!(matches!(t.primal(), Err(Error::InactiveTracer(_)))))
                .join()
                .expect("worker");
        });
        Ok(t)
    })?;
    assert!(matches!(t.square(), Err(Error::InactiveTracer(_))));
    Context::scope(Vmap, || {
        assert!(matches!(t.as_tracer(), Err(Error::InactiveTracer(_))))
    });
    assert_eq!(t.spec(), x.spec());
    Ok(())
}

#[test]
fn traced_inputs_are_rejected_before_data_access_or_side_effects() -> Result<()> {
    let x = Tensor::ones(2, DType::F32, &Device::Cpu)?;
    Context::scope(Jvp, || -> Result<()> {
        let t = x.as_tracer()?;
        macro_rules! rejected {
            ($expr:expr) => {
                assert!(
                    matches!($expr, Err(Error::UnresolvedTracer(_))),
                    "{}",
                    stringify!($expr)
                )
            };
        }
        rejected!(t.to_vec::<f32>());
        rejected!(t.read_scalar_at::<f32>(0));
        rejected!(t.cpu_view());
        rejected!(t.with_cpu_slice::<u8, _>(|_, _| Ok(())));
        assert!(t.storage_base_ptr().is_null());
        assert!(t.weak_storage().upgrade().is_none());
        assert!(!t.is_uniquely_owned());
        rejected!(rivet_core::PrimitiveOp::eager(primitives::Copy, [&t], ()));
        rejected!(bind(primitives::Mul, [&x, &t], ()));
        rejected!(t.transpose(0, 0));
        rejected!(Tensor::stack(&[&x, &t], 0));
        rejected!(Tensor::copy_many_to(std::slice::from_ref(&t), &Device::Cpu));
        rejected!(x.layer_norm(&[2], None, Some(&t), 1e-5));
        rejected!(x.advanced_index(&[AdvancedIndex::Tensor(&t)]));
        let mut rng = Generator::new(7);
        let state = rng.state();
        rejected!(t.rand_like(&mut rng));
        assert_eq!(rng.state(), state);
        let mut dest = ExclusiveTensor::copy_from_tensor(&x)?;
        rejected!(dest.axpy(2., &t));
        assert_eq!(
            dest.into_tensor()
                .expect("restore tensor")
                .to_vec::<f32>()?,
            [1., 1.]
        );
        let id = t.id();
        assert_eq!(t.try_into_exclusive().expect_err("tracer").id(), id);
        Ok(())
    })
}

#[test]
fn abstract_inputs_need_only_a_spec() -> Result<()> {
    use rivet_core::{TensorSpec, TransformKind::Ir};
    let spec = TensorSpec::new((8192, 8192), DType::F32, Device::Cpu);
    assert!(matches!(
        Tensor::abstract_tracer(spec.clone()),
        Err(Error::NoTransformScope)
    ));
    let x = Context::scope(Ir, || -> Result<Tensor> {
        let x = Tensor::abstract_tracer(spec.clone())?;
        assert!(x.is_tracer() && x.is_abstract());
        assert_eq!(x.ir_value_id(), Some(0));
        assert_eq!(x.spec(), &spec);
        assert_eq!(x.logical_bytes(), 256 * 1024 * 1024);
        assert_eq!(x.storage_bytes(), 0);
        assert!(!x.same_storage(&x));
        assert!(x.storage_base_ptr().is_null());
        assert!(x.weak_storage().upgrade().is_none());
        assert!(!x.is_contiguous() && !x.is_fortran_contiguous());
        assert!(matches!(x.primal(), Err(Error::AbstractTracer(_))));
        assert!(matches!(x.layout(), Err(Error::AbstractTracer(_))));
        assert!(matches!(x.stride(), Err(Error::AbstractTracer(_))));
        assert!(matches!(x.strided_index(), Err(Error::AbstractTracer(_))));
        assert!(matches!(
            x.storage_alignment(),
            Err(Error::AbstractTracer(_))
        ));
        assert!(matches!(
            x.effective_alignment(),
            Err(Error::AbstractTracer(_))
        ));
        assert!(matches!(x.cpu_view(), Err(Error::UnresolvedTracer(_))));
        assert!(matches!(x.to_vec::<f32>(), Err(Error::UnresolvedTracer(_))));
        assert!(matches!(x.square(), Err(Error::UnresolvedTracer(_))));
        assert!(x.clone().try_into_exclusive().is_err());
        let out = OpId::Square
            .primitive()
            .abstract_eval(std::slice::from_ref(x.spec()), &Default::default())?;
        assert_eq!(out.tensors[0].concrete().as_ref(), Some(x.spec()));
        Context::scope(Jvp, || -> Result<()> {
            let wrapped = x.as_tracer()?;
            assert!(wrapped.is_abstract());
            assert_eq!(wrapped.primal()?.id(), x.id());
            assert!(matches!(wrapped.layout(), Err(Error::AbstractTracer(_))));
            assert_eq!(x.primal()?.id(), x.id());
            Ok(())
        })?;
        Context::scope(Ir, || -> Result<()> {
            let nested = Tensor::abstract_tracer(spec.clone())?;
            assert_ne!(x.trace_frame(), nested.trace_frame());
            assert_eq!(nested.ir_value_id(), Some(0));
            Ok(())
        })?;
        assert_eq!(
            Tensor::abstract_tracer(spec.clone())?.ir_value_id(),
            Some(1)
        );
        std::thread::scope(|s| {
            s.spawn(|| assert!(matches!(x.primal(), Err(Error::InactiveTracer(_)))));
        });
        Ok(x)
    })?;
    assert_eq!(x.spec(), &spec);
    assert!(matches!(x.primal(), Err(Error::InactiveTracer(_))));
    assert!(matches!(x.layout(), Err(Error::InactiveTracer(_))));
    assert!(matches!(x.square(), Err(Error::InactiveTracer(_))));
    Ok(())
}
