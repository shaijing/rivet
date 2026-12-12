#![cfg(feature = "autograd")]

use rivet_core::{DType, Device, Result, Tensor};

const CPU: Device = Device::Cpu;

fn gradient(x: &Tensor) -> Result<Tensor> {
    let grad = x.grad()?.expect("reachable leaf");
    assert_eq!(grad.shape(), x.shape());
    assert_eq!(grad.dtype(), x.dtype());
    assert_eq!(grad.device(), x.device());
    assert!(!grad.requires_grad());
    Ok(grad)
}

#[test]
fn square_sum_preserves_dtype_and_empty_shapes() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_slice(&[2f64, -3.], 2, &CPU)?
            .to_dtype(dtype)?
            .require_grad()?;
        let loss = x.square()?.sum_all()?;
        assert_eq!(loss.detach().to_dtype(DType::F64)?.to_scalar::<f64>()?, 13.);
        loss.backward()?;
        assert_eq!(
            gradient(&x)?.to_dtype(DType::F64)?.to_vec::<f64>()?,
            [4., -6.]
        );
        for shape in [vec![0], vec![2, 0, 3]] {
            let x = Tensor::zeros(shape, dtype, &CPU)?.require_grad()?;
            x.square()?.sum_all()?.backward()?;
            assert_eq!(gradient(&x)?.elem_count(), 0);
        }
    }
    Ok(())
}

#[test]
fn strided_operands_and_seed_keep_logical_order() -> Result<()> {
    // Both operands alias the same allocation with distinct layouts and identities.
    let base = Tensor::arange(0f32, 12., &CPU)?.reshape([3, 4])?;
    let x = base.narrow(1, 1, 3)?.require_grad()?;
    let y = base.narrow(1, 0, 3)?.transpose(0, 1)?.require_grad()?;
    let seed = Tensor::from_slice(&[1f32, 0., -2.], [3, 1], &CPU)?.broadcast_as([3, 3])?;
    x.mul(&y)?.backward_with(&seed)?;
    assert_eq!(
        gradient(&x)?.to_vec::<f32>()?,
        [0., 4., 8., 0., 0., 0., -4., -12., -20.]
    );
    assert_eq!(
        gradient(&y)?.to_vec::<f32>()?,
        [1., 2., 3., 0., 0., 0., -18., -20., -22.]
    );
    Ok(())
}

#[test]
fn one_sided_multiply_and_scalar_seed() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 3.], 2, &CPU)?.require_grad()?;
    let a = Tensor::from_slice(&[4f64, 5.], 2, &CPU)?;
    let b = Tensor::from_slice(&[-1f64, 2.], 2, &CPU)?;
    let loss = a.mul(&x)?.add(&x.mul(&b)?)?.sum_all()?;
    loss.backward_with(&Tensor::full(-2f64, (), &CPU)?)?;
    assert_eq!(gradient(&x)?.to_vec::<f64>()?, [-6., -14.]);
    assert!(a.grad()?.is_none() && b.grad()?.is_none());
    Ok(())
}

#[test]
fn composed_vjp_matches_directional_finite_difference() -> Result<()> {
    fn f(t: &Tensor) -> Result<Tensor> {
        let z = t.square()?.add(t)?;
        z.mul(&z)?.add(&z)
    }
    let x = Tensor::from_slice(&[0.25f64, -1.75, 2.], 3, &CPU)?;
    let u = Tensor::from_slice(&[1.5f64, 2.25, -0.5], 3, &CPU)?;
    let v = Tensor::from_slice(&[0.3f64, -0.25, 1.5], 3, &CPU)?;
    let leaf = x.require_grad()?;
    f(&leaf)?.backward_with(&v)?;
    let adjoint = gradient(&leaf)?.dot(&u)?.to_scalar::<f64>()?;
    for h in [1e-5, 1e-6] {
        let step = u.mul_scalar(h)?;
        let diff = f(&x.add(&step)?)?.sub(&f(&x.sub(&step)?)?)?;
        let numeric = diff.dot(&v)?.to_scalar::<f64>()? / (2. * h);
        assert!(
            (numeric - adjoint).abs() <= 1e-7 + 1e-5 * adjoint.abs(),
            "{numeric} vs {adjoint}"
        );
    }
    Ok(())
}

#[test]
fn sum_all_broadcasts_the_scalar_at_its_storage_offset() -> Result<()> {
    let seed = Tensor::from_slice(&[0f64, 2.5], 2, &CPU)?.get(1)?;
    for shape in [vec![], vec![3, 2]] {
        let x = Tensor::ones(shape, DType::F64, &CPU)?.require_grad()?;
        x.sum_all()?.backward_with(&seed)?;
        let dx = gradient(&x)?;
        assert_eq!(dx.to_vec::<f64>()?, vec![2.5; x.elem_count()]);
    }
    Ok(())
}
