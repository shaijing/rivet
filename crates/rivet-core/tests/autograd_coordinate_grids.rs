#![cfg(feature = "autograd")]
use rivet_core::{
    BackendOp, DType, Device, GridIndexing, Result, Tensor,
    autograd::{Expr, TensorSpec, grad, linearize_many, make_ir},
};

const CPU: Device = Device::Cpu;

fn check(t: &Tensor, shape: &[usize], dtype: DType, expected: &[f64]) -> Result<()> {
    assert_eq!(t.dims(), shape);
    assert_eq!(t.dtype(), dtype);
    assert_eq!(t.to_dtype(DType::F64)?.to_vec::<f64>()?, expected);
    Ok(())
}

#[test]
fn coordinate_views_and_stack_have_the_same_analytic_transpose() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let vec = |values: &[f64]| Tensor::from_slice(values, values.len(), &CPU)?.to_dtype(dtype);
        let x = vec(&[0., 1., 0., 3.])?.reshape([2, 2])?.get_on_dim(1, 1)?;
        let y = vec(&[2., 4., 6.])?;
        let xs = [x, y];
        let ds = [vec(&[2., -1.])?, vec(&[3., -2., 4.])?];
        for op in [BackendOp::Meshgrid, BackendOp::CartesianGrid] {
            assert!(CPU.supports_backward_order(op, dtype, 3));
        }
        for indexing in [GridIndexing::IJ, GridIndexing::XY] {
            let xy = indexing == GridIndexing::XY;
            let dims = if xy { [3, 2] } else { [2, 3] };
            let mut gx = [0.; 2];
            let mut gy = [0.; 3];
            let mut tx = vec![];
            let mut ty = vec![];
            let mut stacked = vec![];
            let mut primal = vec![];
            let mut weights = vec![];
            for k in 0..6 {
                let (i, j) = if xy { (k % 2, k / 2) } else { (k / 3, k % 3) };
                tx.push([2., -1.][i]);
                ty.push([3., -2., 4.][j]);
                stacked.extend([tx[k], ty[k]]);
                primal.extend([[1., 3.][i], [2., 4., 6.][j]]);
                let w = k as f64;
                weights.extend([w, -w]);
                gx[i] += 1. + w;
                gy[j] += 1. - w;
            }
            let grid_shape = [dims[0], dims[1], 2];
            let seeds = [
                Tensor::ones(dims, dtype, &CPU)?,
                Tensor::ones(dims, dtype, &CPU)?,
                vec(&weights)?.reshape(grid_shape)?,
            ];
            let (values, push) = linearize_many(
                |inputs| {
                    let coordinates = inputs.iter().collect::<Vec<_>>();
                    let mut outputs = Tensor::meshgrid(&coordinates, indexing)?;
                    outputs.push(Tensor::cartesian_grid(&coordinates, indexing)?);
                    Ok(outputs)
                },
                &xs,
            )?;
            assert!(values[0].same_storage(&xs[0]));
            assert!(values[2].is_contiguous() && !values[2].same_storage(&xs[0]));
            check(&values[2], &grid_shape, dtype, &primal)?;
            let p = make_ir(
                |a| {
                    let inputs = a.iter().collect::<Vec<_>>();
                    let mut outputs = Expr::meshgrid(&inputs, indexing)?;
                    outputs.push(Expr::cartesian_grid(&inputs, indexing)?);
                    Ok(outputs)
                },
                &xs.each_ref().map(TensorSpec::of),
            )?;
            let (result, staged) = p.linearize()?.run(&xs)?;
            check(&result[2], &grid_shape, dtype, &primal)?;
            for map in [push.verified()?, staged, p.verify_linear()?] {
                let reverse = map.transpose()?;
                let g = reverse.apply(&seeds)?;
                check(&g[0], &[2], dtype, &gx)?;
                check(&g[1], &[3], dtype, &gy)?;
                for f in [map, reverse.transpose()?] {
                    let tangent = f.apply(&ds)?;
                    check(&tangent[0], &dims, dtype, &tx)?;
                    check(&tangent[1], &dims, dtype, &ty)?;
                    check(&tangent[2], &grid_shape, dtype, &stacked)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn repeated_vector_empty_axis_and_higher_order() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, -2.], 2, &CPU)?.require_grad()?;
    let empty = Tensor::zeros(0, DType::F64, &CPU)?;
    let y = Tensor::cartesian_grid(&[&empty, &x], GridIndexing::IJ)?;
    y.sum_all()?.backward()?;
    check(&x.grad()?.unwrap(), &[2], DType::F64, &[0., 0.])?;
    let f = |t: &Tensor| {
        Tensor::cartesian_grid(&[t, t], GridIndexing::XY)?
            .square()?
            .sum_all()
    };
    let second = grad(|t| grad(f)(t)?.sum_all())(&x)?;
    check(&second, &[2], DType::F64, &[8., 8.])?;
    Ok(())
}

#[test]
fn disjoint_placements_preserve_signed_zero_without_changing_scatter() -> Result<()> {
    let x = Tensor::from_slice(&[-0f64, 0.], 2, &CPU)?;
    let args = std::slice::from_ref(&x);
    let p = make_ir(
        |a| {
            Ok(vec![Expr::cartesian_grid(
                &[&a[0], &a[0]],
                GridIndexing::IJ,
            )?])
        },
        &[TensorSpec::of(&x)],
    )?
    .optimized()?;
    let eager = linearize_many(
        |a| {
            Ok(vec![Tensor::cartesian_grid(
                &[&a[0], &a[0]],
                GridIndexing::IJ,
            )?])
        },
        args,
    )?
    .1
    .verified()?;
    let expected = [true, true, true, false, false, true, false, false];
    for output in [
        p.run(args)?,
        p.compile()?.run(args)?,
        p.verify_linear()?.apply(args)?,
        eager.apply(args)?,
    ] {
        let signs = output[0]
            .to_vec::<f64>()?
            .iter()
            .map(|v| v.is_sign_negative())
            .collect::<Vec<_>>();
        assert_eq!(signs, expected);
    }
    let ids = Tensor::from_slice(&[0i64, 1], 2, &CPU)?;
    let normal = rivet_core::autograd::IndexAction::new(x.shape(), &ids, 0, true)?.transpose();
    let added = rivet_core::autograd::Primitive::Index(normal).execute(&[&x])?;
    assert!(added.to_vec::<f64>()?.iter().all(|z| z.is_sign_positive()));
    Ok(())
}
