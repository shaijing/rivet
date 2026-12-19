use rivet_core::{
    BatchKind, Device, Error, OpId, Result, Tensor, TransformContext as Context,
    TransformKind::Vmap, make_ir,
};

#[test]
fn static_rules_and_hidden_axis() -> Result<()> {
    assert_eq!(OpId::Neg.primitive().batch_kind, BatchKind::Elementwise);
    assert_eq!(
        OpId::BroadcastAdd.primitive().batch_kind,
        BatchKind::Broadcasting
    );
    assert_eq!(
        OpId::DynamicSlice.primitive().batch_kind,
        BatchKind::Unsupported
    );
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?.reshape((2, 3))?;
    assert!(matches!(x.as_batch_tracer(0), Err(Error::NoTransformScope)));
    let escaped = Context::scope(Vmap, || -> Result<_> {
        assert!(x.as_batch_tracer(2).is_err());
        let t = x.as_batch_tracer(1)?;
        assert_eq!(t.batch_dim(), Some(1));
        assert_eq!(t.dims(), [2]);
        assert!(t.layout().is_err());
        assert!(t.as_batch_tracer(0).is_err());
        assert!(x.as_batch_tracer(0).is_err());
        assert!(t.flatten_all().is_err());
        let y = t.neg()?.add_scalar(2i32)?;
        assert_eq!(y.batch_dim(), Some(1));
        assert_eq!(y.primal()?.to_vec::<i32>()?, [2, 1, 0, -1, -2, -3]);
        Ok(y)
    })?;
    assert!(matches!(escaped.neg(), Err(Error::InactiveTracer(_))));
    Ok(())
}

#[test]
fn mixed_axes_and_shared_values() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?.reshape((2, 3))?;
    let y = x.transpose(0, 1)?;
    let bias = Tensor::from_slice(&[10i32, 20], 2, &Device::Cpu)?;
    Context::scope(Vmap, || {
        let a = x.as_batch_tracer(1)?;
        let b = y.as_batch_tracer(0)?;
        let z = a.add(&b)?.add(&bias)?;
        assert_eq!(z.batch_dim(), Some(0));
        assert_eq!(z.primal()?.to_vec::<i32>()?, [10, 26, 12, 28, 14, 30]);
        Ok(())
    })
}

#[test]
fn nested_frames_and_parent_ir() -> Result<()> {
    let x = Tensor::arange(0i32, 6, &Device::Cpu)?.reshape((2, 3))?;
    let f = |x: &Tensor| {
        Context::scope(Vmap, || -> Result<_> {
            let outer = x.as_batch_tracer(0)?;
            let y = Context::scope(Vmap, || -> Result<_> {
                assert_eq!(outer.batch_dim(), None);
                let inner = outer.as_batch_tracer(0)?;
                assert_eq!(inner.rank(), 0);
                Ok(inner.mul(&inner)?.primal()?.clone())
            })?;
            assert_eq!(y.batch_dim(), Some(0));
            Ok(y.primal()?.clone())
        })
    };
    assert_eq!(f(&x)?.to_vec::<i32>()?, [0, 1, 4, 9, 16, 25]);
    let hlo = make_ir(|xs| f(&xs[0]), std::slice::from_ref(x.spec()))?.stablehlo_ir()?;
    assert_eq!(hlo.matches("stablehlo.multiply").count(), 1, "{hlo}");
    Ok(())
}
