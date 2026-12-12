#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, detect_anomaly, grad, graph},
};
const CPU: Device = Device::Cpu;

#[test]
fn duplicate_edges_shared_roots_and_storage_release() -> Result<()> {
    let x = Tensor::ones(8, DType::F64, &CPU)?.require_grad()?;
    let weak = x.weak_storage();
    let view = x.narrow(0, 1, 3)?;
    let y = view.mul(&view)?;
    let z = y.sum_all()?;
    let descriptor = graph(&[y.clone(), z.clone(), y.clone()])?;
    assert_eq!(descriptor.roots(), [y.id(), z.id(), y.id()]);
    assert_eq!(descriptor.nodes().len(), 4);
    let product = descriptor.nodes().iter().find(|n| n.id == y.id()).unwrap();
    assert_eq!(product.inputs.as_ref(), [Some(view.id()), Some(view.id())]);
    assert_eq!(product.snapshot_bytes, 8 * 8);
    assert_eq!(product.op, "mul");
    let json: serde_json::Value = serde_json::from_str(&descriptor.to_json()).unwrap();
    assert_eq!(json["roots"][0], y.id().as_u64());
    assert_eq!(json["roots"][2], y.id().as_u64());
    let edge = format!("n{} -> n{}", view.id().as_u64(), y.id().as_u64());
    assert_eq!(descriptor.to_dot().matches(&edge).count(), 2);
    assert!(x.grad()?.is_none());
    drop((x, view, y, z));
    assert!(weak.upgrade().is_none());
    assert_eq!(descriptor.nodes().len(), 4);
    Ok(())
}

#[test]
fn nested_projection_edges_and_diagnostic_shapes() -> Result<()> {
    let x = Tensor::full(0.5f32, (), &CPU)?;
    let outer = grad(|a| {
        grad(|t| {
            let z = t.sin()?.mul(a)?;
            let report = z.graph()?;
            let root = &report.nodes()[0];
            assert_ne!(root.layer, 0);
            assert_ne!(root.parent_layer, 0);
            assert!(report.nodes().iter().any(|n| Some(n.id) == root.outer));
            assert!(report.to_dot().contains("style=dashed"));
            Ok(z)
        })(a)
    });
    assert!(outer(&x)?.to_scalar::<f32>()?.is_finite());
    let y = x.require_grad()?;
    let report = detect_anomaly(|| y.expm1()?.add_scalar(1f32)?.graph())?;
    let exp = report.nodes().iter().find(|n| n.op == "expm1").unwrap();
    assert_eq!(exp.shape.as_ref().unwrap().rank(), 0);
    assert_eq!(exp.dtype, Some(DType::F32));
    assert!(matches!(x.graph(),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::NoGraph));
    assert!(graph(&[]).is_err());
    Ok(())
}

#[test]
fn deep_graph_inspection_is_iterative() {
    let mut x = Tensor::full(0.5f64, (), &CPU)
        .unwrap()
        .require_grad()
        .unwrap();
    for _ in 0..12000 {
        x = x.neg().unwrap();
    }
    let description = x.graph().unwrap();
    drop(x);
    assert_eq!(description.nodes().len(), 12001);
    assert_eq!(description.nodes().last().unwrap().op, "leaf");
}
