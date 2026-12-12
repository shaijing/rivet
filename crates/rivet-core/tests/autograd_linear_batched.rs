#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{TensorSpec, grad, linearize, make_ir},
};

#[test]
fn whole_tiles_share_one_program_per_width() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_slice(&[2f64, -3.], 2, &Device::Cpu)?.to_dtype(dtype)?;
        let (_, f) = linearize(|t| t.square()?.sum_all(), &x)?;
        assert!(f.batch_restriction().is_none());
        let p = make_ir(
            |t| Ok(vec![t[0].square()?.sum_all()?]),
            &[TensorSpec::of(&x)],
        )?;
        let (_, staged) = p.linearize()?.run(std::slice::from_ref(&x))?;
        for m in [f.verified()?, staged] {
            for n in [0, 1, 7, 32, 1024] {
                let ds = Tensor::ones([n, 2], dtype, &Device::Cpu)?;
                let (ys, stats) = m.apply_batched_with_stats(&[ds], 3)?;
                assert_eq!(stats.lanes, n);
                assert_eq!(stats.chunks, n.div_ceil(3).max(1));
                assert_eq!(stats.programs, if n > 3 && n % 3 != 0 { 2 } else { 1 });
                assert_eq!(ys[0].to_dtype(DType::F64)?.to_vec::<f64>()?, vec![-2.; n]);
                let seed = Tensor::ones(n, dtype, &Device::Cpu)?;
                let dx = m.transpose()?.apply_batched(&[seed], 8)?;
                assert_eq!(dx[0].dims(), [n, 2]);
                assert_eq!(
                    dx[0].to_dtype(DType::F64)?.to_vec::<f64>()?,
                    [4., -6.].repeat(n)
                );
            }
        }
        let (_, relu) = linearize(Tensor::relu, &x)?;
        assert!(relu.batch_restriction().is_some());
    }
    Ok(())
}

#[test]
fn chunk_stitching_retains_residual_dependencies() -> Result<()> {
    let ds = Tensor::from_slice(&[1f64, 2., 3., 4., 5.], 5, &Device::Cpu)?;
    let x = Tensor::full(3f64, (), &Device::Cpu)?;
    let derivative = grad(|a| {
        let (_, l) = linearize(Tensor::square, a)?;
        l.verified()?.apply_batched(std::slice::from_ref(&ds), 2)?[0].sum_all()
    });
    assert_eq!(derivative(&x)?.to_scalar::<f64>()?, 30.);
    Ok(())
}

#[test]
fn pullback_reports_when_a_kernel_requires_separate_lanes() -> Result<()> {
    use rivet_core::autograd::{vjp, vjp_many};
    let x = Tensor::full(3f64, (), &Device::Cpu)?;
    let (_, pb) = vjp(Tensor::square, &x)?;
    assert!(pb.batch_restriction().is_none());
    let seed = Tensor::ones(33, DType::F64, &Device::Cpu)?;
    assert_eq!(pb.apply_batched(&seed, 16)?.to_vec::<f64>()?, [6.; 33]);
    let (_, pair) = vjp_many(
        |p| Ok(vec![p[0].square()?, p[0].clone()]),
        std::slice::from_ref(&x),
    )?;
    assert!(pair.batch_restriction().is_none());
    let out = pair.apply_batched(&[seed.clone(), seed.clone()], 16)?;
    assert_eq!(out[0].to_vec::<f64>()?, [7.; 33]);
    let (_, relu) = vjp(Tensor::relu, &x)?;
    assert!(
        relu.batch_restriction()
            .expect("masked fallback")
            .contains("relu")
    );
    assert_eq!(relu.apply_batched(&seed, 16)?.to_vec::<f64>()?, [1.; 33]);
    Ok(())
}
