#![cfg(feature = "autograd")]
use rivet_core::{
    Device, RandomKey, Result, Tensor,
    autograd::{Expr, PrimitiveId, PrimitiveRegistry, TensorSpec, jit_with_static, make_ir},
};
use std::cell::RefCell;

#[test]
fn static_rule_versions_and_streams_do_not_pin_dynamic_inputs() -> Result<()> {
    let registry = RefCell::new(PrimitiveRegistry::new());
    let x = Tensor::full(3f64, (), &Device::Cpu)?;
    let storage = x.weak_storage();
    let specs = [TensorSpec::of(&x)];
    let first = registry.borrow_mut().register(
        "loss",
        1,
        make_ir(|xs| Ok(vec![xs[0].square()?]), &specs)?,
    )?;
    let jit = jit_with_static(|xs: &[Expr], key: &(PrimitiveId, RandomKey)| {
        let y = registry.borrow().resolve(&key.0)?.replay(xs)?.remove(0);
        Ok(vec![y.mul(&y.random_uniform(key.1)?)?])
    });
    let stream = RandomKey::new(44);
    let one = (first, stream);
    let scale = |key: RandomKey| key.uniform((), x.dtype(), &Device::Cpu)?.to_scalar::<f64>();
    let eval = |key: &(PrimitiveId, RandomKey)| {
        jit.run(std::slice::from_ref(&x), key)?[0].to_scalar::<f64>()
    };
    assert_eq!(eval(&one)?, 9. * scale(stream)?);
    let second =
        registry
            .borrow_mut()
            .register("loss", 2, make_ir(|xs| Ok(vec![xs[0].neg()?]), &specs)?)?;
    assert_eq!(eval(&(second.clone(), stream))?, -3. * scale(stream)?);
    assert_eq!(
        eval(&(second, stream.fold_in(1)))?,
        -3. * scale(stream.fold_in(1))?
    );
    assert_eq!(eval(&one)?, 9. * scale(stream)?);
    drop(x);
    assert!(storage.upgrade().is_none());
    assert_eq!(jit.cache_size(), 3);
    Ok(())
}
