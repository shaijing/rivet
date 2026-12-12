#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{AutogradErrorKind, grad, grad_wrt, vjp, vjp_many, vjp_structured},
};

const CPU: Device = Device::Cpu;

fn mismatch<T>(answer: Result<T>) {
    assert!(matches!(answer,Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::SeedMismatch));
}

#[test]
fn single_strided_seeds_match_repeated_pullbacks() -> Result<()> {
    let x = Tensor::arange(0f32, 6., &CPU)?.reshape([2, 3])?;
    let (_, pb) = vjp(|t| t.sin()?.t(), &x)?;
    let seeds = Tensor::arange(0f32, 30., &CPU)?
        .reshape([5, 2, 3])?
        .t()?
        .require_grad()?;
    let rows = (0..5)
        .map(|i| pb.apply(&seeds.get(i)?))
        .collect::<Result<Vec<_>>>()?;
    let expected = Tensor::stack(&rows.iter().collect::<Vec<_>>(), 0)?;
    for chunk in [1, 2, 5, 8, usize::MAX] {
        let batch = pb.apply_batched(&seeds, chunk)?;
        assert_eq!(batch.dims(), [5, 2, 3]);
        assert!(!batch.requires_grad() && batch.is_contiguous());
        assert_eq!(batch.to_vec::<f32>()?, expected.to_vec::<f32>()?);
    }
    assert!(seeds.grad()?.is_none());
    assert!(pb.apply_batched(&seeds, 0).is_err());
    mismatch(pb.apply_batched(&x, 1));
    mismatch(pb.apply_batched(&Tensor::ones([2, 3, 2], DType::F64, &CPU)?, 1));
    let empty = Tensor::zeros([0, 3, 2], DType::F32, &CPU)?;
    assert_eq!(pb.apply_batched(&empty, 2)?.dims(), [0, 2, 3]);
    Ok(())
}

#[test]
fn multiple_outputs_preserve_shapes_and_dtypes_of_unused_inputs() -> Result<()> {
    let a = Tensor::full(3f64, (), &CPU)?;
    let b = Tensor::full(2f64, (), &CPU)?;
    let unused = Tensor::zeros([2, 0], DType::F32, &CPU)?;
    let (_, pb) = vjp_many(
        |p| Ok(vec![p[0].mul(&p[1])?, p[0].add(&p[1])?]),
        &[a, b, unused],
    )?;
    let v = Tensor::arange(1f64, 5., &CPU)?;
    let u = Tensor::full(2f64, (), &CPU)?.expand(4)?;
    mismatch(pb.apply_batched(&[], 1));
    mismatch(pb.apply_batched(&[v.clone(), u.narrow(0, 0, 3)?], 1));
    mismatch(pb.apply_batched(&[v.clone(), u.narrow(0, 0, 0)?], 1));
    let grads = pb.apply_batched(&[v, u], 3)?;
    assert_eq!(grads[0].to_vec::<f64>()?, [4., 6., 8., 10.]);
    assert_eq!(grads[1].to_vec::<f64>()?, [5., 8., 11., 14.]);
    assert_eq!(grads[2].dims(), [4, 2, 0]);
    assert_eq!(grads[2].dtype(), DType::F32);
    Ok(())
}

#[test]
fn nested_tree_batch_retains_input_and_seed_dependencies() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], 2, &CPU)?;
    let g = Tensor::arange(1f64, 7., &CPU)?.reshape([3, 2])?;
    let both = grad_wrt(
        |p| {
            let (_, pb) = vjp_structured(|xs| Ok((xs[0].square()?, vec![xs[0].clone()])), &p[..1])?;
            mismatch(pb.apply_batched(&(p[1].clone(), vec![]), 2));
            pb.apply_batched(&(p[1].clone(), vec![p[1].clone()]), 2)?[0].sum_all()
        },
        [0, 1],
    )?;
    let answer = both(&[x, g])?;
    assert_eq!(answer[0].to_vec::<f64>()?, [18., 24.]);
    assert_eq!(answer[1].to_vec::<f64>()?, [3., 5., 3., 5., 3., 5.]);
    Ok(())
}

#[test]
fn escaped_pullback_cannot_bypass_scope_with_an_empty_batch() -> Result<()> {
    let x = Tensor::full(1f64, (), &CPU)?;
    let mut escaped = None;
    let _ = vjp(
        |t| {
            let (y, inner) = vjp(Tensor::square, t)?;
            escaped = Some(inner);
            Ok(y)
        },
        &x,
    )?;
    let empty = Tensor::zeros(0, DType::F64, &CPU)?;
    assert!(
        matches!(escaped.unwrap().apply_batched(&empty,1),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::HigherOrderUnsupported)
    );
    let (_, ordinary) = vjp(Tensor::square, &x)?;
    assert!(
        matches!(grad(|_|ordinary.apply_batched(&empty,1)?.sum_all())(&x),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::HigherOrderUnsupported)
    );
    Ok(())
}
