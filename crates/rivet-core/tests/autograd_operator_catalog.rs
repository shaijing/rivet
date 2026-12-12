#![cfg(feature = "autograd")]
use rivet_core::{
    BackendOp, DType, Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, PrimitiveRegistry, TensorSpec, grad, make_ir},
};
use std::collections::HashSet;
const CPU: Device = Device::Cpu;

#[test]
fn every_backend_name_round_trips_and_versions_replace_entries() -> Result<()> {
    let mut r = PrimitiveRegistry::new();
    for dtype in [DType::F32, DType::F64, DType::I64] {
        for order in [1, 2, 3] {
            let rows = r.backend_capabilities(&CPU, dtype, order)?;
            assert_eq!(rows.len(), BackendOp::ALL.len());
            let mut names = HashSet::new();
            for (name, forward, reverse) in rows {
                assert!(names.insert(name));
                let op = name.parse::<BackendOp>()?;
                assert_eq!(op.name(), name);
                assert_eq!(CPU.supports(op, dtype), forward);
                assert_eq!(CPU.supports_backward_order(op, dtype, order), reverse);
            }
        }
    }
    assert!(r.backend_capabilities(&CPU, DType::F64, 0).is_err());
    let rule = make_ir(
        |a| Ok(vec![a[0].clone()]),
        &[TensorSpec::new((), DType::F64, CPU)?],
    )?;
    r.register("z", 1, rule.clone())?;
    let a = r.register("a", 1, rule.clone())?;
    let z = r.register("z", 2, rule)?;
    assert_eq!(r.extensions(), [a, z]);
    Ok(())
}

#[test]
fn piecewise_contract_checks_boundaries_and_both_operands() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_slice(&[-1., 0., 1.], 3, &CPU)?.to_dtype(dtype)?;
        let t = x.require_grad()?;
        let y = Tensor::ones(3, dtype, &CPU)?;
        for result in [
            t.floor(),
            t.ceil(),
            t.round(),
            t.trunc(),
            t.sign(),
            t.fmod(&y),
            y.fmod(&t),
            t.remainder(&y),
            y.remainder(&t),
            t.floor_divide(&y),
            y.floor_divide(&t),
        ] {
            assert!(
                matches!(result,Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::BackwardUnsupported)
            );
        }
        assert!(t.grad()?.is_none());
        let zero = x.zeros_like()?;
        let ids = Tensor::from_slice(&[0i64, 0, 1], 3, &CPU)?;
        let dx = grad(|z| {
            z.abs()?
                .add(&z.maximum(&zero)?)?
                .index_select(&ids, 0)?
                .sum_all()
        })(&x)?;
        assert_eq!(dx.to_dtype(DType::F64)?.to_vec::<f64>()?, [-2., 0.5, 0.]);
    }
    Ok(())
}
