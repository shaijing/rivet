#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Error, Result, Tensor,
    autograd::{jvp_many, vjp_many},
};
const CPU: Device = Device::Cpu;

#[test]
fn sparse_pivoting_and_duplicate_entries_match_dense_solve_and_its_adjoint() -> Result<()> {
    let columns = Tensor::from_slice(&[2i32, 1, 1, 0, 1, 0, 2], 7, &CPU)?;
    let ptr = Tensor::from_slice(&[0i64, 3, 5, 7], 4, &CPU)?;
    let flat = Tensor::from_slice(&[2i64, 1, 1, 3, 4, 6, 8], 7, &CPU)?;
    for dtype in [DType::F32, DType::F64] {
        let a = Tensor::from_slice(&[1., 3., -1., 3., 1., 1., 4.], 7, &CPU)?.to_dtype(dtype)?;
        let b = Tensor::arange(1f64, 7., &CPU)?
            .reshape([2, 3])?
            .t()?
            .to_dtype(dtype)?;
        let args = [a, b];
        let directions = [args[0].ones_like()?, args[1].ones_like()?];
        for transpose in [false, true] {
            let evaluate = |p: &[Tensor], sparse: bool| {
                let result = if sparse {
                    p[0].sparse_solve(&columns, &ptr, &p[1], transpose)?
                } else {
                    let dense = Tensor::zeros(9, dtype, &CPU)?
                        .index_add(&flat, &p[0], 0)?
                        .reshape([3, 3])?;
                    dense.solve_with_options(&p[1], transpose, false)?
                };
                Ok(vec![result])
            };
            let sparse = |p: &[Tensor]| evaluate(p, true);
            let dense = |p: &[Tensor]| evaluate(p, false);
            let (value, tangent) = jvp_many(sparse, &args, &directions)?;
            let (reference, expected) = jvp_many(dense, &args, &directions)?;
            let (_, pull) = vjp_many(sparse, &args)?;
            let (_, other) = vjp_many(dense, &args)?;
            let grad = pull.apply(&directions[1..])?;
            let target = other.apply(&directions[1..])?;
            for (x, y) in [
                (&value[0], &reference[0]),
                (&tangent[0], &expected[0]),
                (&grad[0], &target[0]),
                (&grad[1], &target[1]),
            ] {
                assert!(x.all_close(y, 1e-6, 1e-6, false)?);
            }
            let d = grad[0].to_dtype(DType::F64)?.to_vec::<f64>()?;
            assert_eq!(d[1], d[2]);
        }
    }
    Ok(())
}

#[test]
fn validate_structure_and_singularity_before_publication() -> Result<()> {
    let a = Tensor::ones(2, DType::F64, &CPU)?;
    let solve = |cols: &[i64], ptr: &[i64]| {
        a.sparse_solve(
            &Tensor::from_slice(cols, cols.len(), &CPU)?,
            &Tensor::from_slice(ptr, ptr.len(), &CPU)?,
            &a,
            false,
        )
    };
    for ptr in [[0, 2, 1], [0, 3, 2], [1, 1, 2], [0, -1, 2]] {
        assert!(solve(&[0, 1], &ptr).is_err());
    }
    assert!(matches!(
        solve(&[0, -1], &[0, 1, 2]),
        Err(Error::NegativeIndex { .. })
    ));
    assert!(matches!(
        solve(&[0, 2], &[0, 1, 2]),
        Err(Error::InvalidIndex { .. })
    ));
    assert!(matches!(
        solve(&[0, 0], &[0, 1, 2]),
        Err(Error::SingularMatrix { index: 1 })
    ));
    assert_eq!(solve(&[0, 1], &[0, 1, 2])?.to_vec::<f64>()?, [1., 1.]);
    Ok(())
}

#[test]
fn large_diagonal_uses_sparse_rows() -> Result<()> {
    let n = 16_384;
    let cols = Tensor::arange(0i64, n, &CPU)?;
    let ptr = Tensor::arange(0i64, n + 1, &CPU)?;
    let d = Tensor::full(2f64, n as usize, &CPU)?;
    let y = d.sparse_solve(&cols, &ptr, &d, false)?;
    assert_eq!(y.sum_all()?.to_scalar::<f64>()?, n as f64);
    Ok(())
}
