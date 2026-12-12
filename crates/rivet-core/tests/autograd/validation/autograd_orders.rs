#![cfg(feature = "autograd")]

use rivet_core::{
    BackendOp, DType, Device, Error, Result, Tensor, TensorIndex,
    autograd::{AutogradErrorKind, grad, grad_wrt, vjp},
};

const CPU: Device = Device::Cpu;

fn apply(op: BackendOp, x: &Tensor) -> Result<Tensor> {
    use BackendOp::*;
    let ones = |shape: &[usize]| Tensor::ones(shape, x.dtype(), &CPU);
    match op {
        AdvancedIndex => x.advanced_index(&[rivet_core::AdvancedIndex::Tensor(
            &Tensor::from_slice(&[0i64, 0, 1], 3, &CPU)?,
        )]),
        Addmm => ones(&[2, 2])?.addmm(x, &x.t()?, 1., 1.),
        Addmv => ones(&[2])?.addmv(x, &ones(&[3])?, 1., 1.),
        Addr => x.addr(&ones(&[2])?, &x.get(0)?, 1., 1.),
        Addbmm => ones(&[2, 2])?.addbmm(&x.unsqueeze(0)?, &x.t()?.unsqueeze(0)?, 1., 1.),
        Baddbmm => ones(&[1, 2, 2])?.baddbmm(&x.unsqueeze(0)?, &x.t()?.unsqueeze(0)?, 1., 1.),
        BatchedAddmm => {
            ones(&[1, 2, 2])?.batched_addmm(&x.unsqueeze(0)?, &x.t()?.unsqueeze(0)?, 1., 1., false)
        }
        BatchMv => x.unsqueeze(0)?.batch_mv(&ones(&[1, 3])?, false),
        BatchAddmv => ones(&[1, 2])?.batch_addmv(&x.unsqueeze(0)?, &ones(&[1, 3])?, 1., 1., false),
        MatrixExp => x.narrow(1, 0, 2)?.matrix_exp(),
        MatrixPower => x.narrow(1, 0, 2)?.matrix_power(3),
        Qr => x.qr().map(|(_, r)| r),
        Lu => x.lu().map(|(_, _, u)| u),
        Lstsq => x.lstsq(&ones(&[2])?),
        Pinv => x.pinv(),
        Eig => x.narrow(1, 0, 2)?.eig().map(|(w, _)| w),
        Eigh => x.narrow(1, 0, 2)?.eigh(false).map(|(w, _)| w),
        Eigvalsh => x.narrow(1, 0, 2)?.eigvalsh(true),
        Svd => x.svd().map(|(_, s, _)| s),
        Svdvals => x.svdvals(),
        Cholesky => x
            .gram(false)?
            .add(&Tensor::eye(2, 2, 0, x.dtype(), &CPU)?)?
            .cholesky(false),
        CholeskySolve => x.narrow(1, 0, 2)?.cholesky_solve(&ones(&[2])?, false, true),
        MatrixCopy => x.matrix_copy(true, -2.),
        SymmetricRank1Update => ones(&[3, 3])?.symmetric_rank1_update(&x.get(0)?, 1., 1., false),
        SymmetricRank2Update => {
            ones(&[3, 3])?.symmetric_rank2_update(&x.get(0)?, &x.get(1)?, 1., 1., true)
        }
        SymmetricRank2kUpdate => ones(&[2, 2])?.symmetric_rank2k_update(x, x, false, 1., 1., false),
        Gram => x.gram(false),
        GramUpdate => ones(&[2, 2])?.gram_update(x, false, 1., 1., false),
        SymmetricMatmul => x.narrow(1, 0, 2)?.symmetric_matmul(x, false),
        SymmetricMatmulWithSide => x.narrow(1, 0, 2)?.symmetric_matmul_with_side(
            &x.t()?,
            true,
            rivet_core::MatrixSide::Right,
        ),
        SymmetricMv => x.narrow(1, 0, 2)?.symmetric_mv(&ones(&[2])?, true),
        TriangularMv => x.narrow(1, 0, 2)?.triangular_mv(&ones(&[2])?, false, false),
        TriangularMatmul => x.narrow(1, 0, 2)?.triangular_matmul(x, false, false),
        TriangularMatmulWithOptions => x
            .narrow(1, 0, 2)?
            .triangular_matmul_with_options(x, Default::default()),
        TriangularSolve => x
            .narrow(1, 0, 2)?
            .triangular_solve(&ones(&[2])?, true, false),
        TriangularSolveWithOptions => x
            .narrow(1, 0, 2)?
            .triangular_solve_with_options(&ones(&[2, 3])?, Default::default()),
        BatchTriangularSolve => x
            .narrow(1, 0, 2)?
            .unsqueeze(0)?
            .batch_triangular_solve(&ones(&[1, 2, 3])?, Default::default()),
        BatchTriangularSolveVector => x
            .narrow(1, 0, 2)?
            .unsqueeze(0)?
            .batch_triangular_solve_vector(&ones(&[1, 2])?, Default::default()),
        SparseSolve => {
            let columns = Tensor::from_slice(&[0i64, 1, 0, 1], 4, &CPU)?;
            let pointers = Tensor::from_slice(&[0i64, 2, 4], 3, &CPU)?;
            let a = x
                .narrow(1, 0, 2)?
                .add(&Tensor::eye(2, 2, 0, x.dtype(), &CPU)?)?
                .reshape(4)?;
            a.sparse_solve(&columns, &pointers, x, false)
        }
        Solve | SolveWithOptions | Inverse | Det | Slogdet => {
            let a = x
                .narrow(1, 0, 2)?
                .add(&Tensor::eye(2, 2, 0, x.dtype(), &CPU)?)?;
            match op {
                Solve => a.solve(&x.get(0)?.narrow(0, 0, 2)?),
                SolveWithOptions => a.solve_with_options(x, true, false),
                Inverse => a.inverse(),
                Det => a.det(),
                Slogdet => a.slogdet().map(|v| v.1),
                _ => unreachable!(),
            }
        }
        Add => x.add(x),
        Mul => x.mul(x),
        SumAll => x.sum_all(),
        Div => ones(&[2, 3])?.div(x),
        Sub => x.sub(&ones(&[2, 3])?),
        BroadcastAs => x.broadcast_as([3, 2, 3]),
        BroadcastMatmul => x.broadcast_matmul(&ones(&[2, 3, 4])?),
        BroadcastAdd => x.broadcast_add(&ones(&[2, 1])?),
        BroadcastDiv => ones(&[2, 1])?.broadcast_div(x),
        BroadcastMul => x.broadcast_mul(&ones(&[3])?),
        BroadcastSub => x.broadcast_sub(&ones(&[3])?),
        BroadcastLeft => x.broadcast_left([3, 2]),
        Expand => x.expand([4, 2, 3]),
        MeanAll => x.mean_all(),
        MeanDims => x.mean_dims(&[-1, 0], true),
        MeanKeepdim => x.mean_keepdim(0),
        SumDims => x.reshape([2, 1, 3])?.sum_dims(&[-1, 0], false),
        SumKeepdim => x.sum_keepdim(1),
        SqueezeAll => x.reshape([1, 2, 1, 3])?.squeeze_all(),
        FlattenFrom => x.reshape([1, 2, 3])?.flatten_from(1),
        FlattenTo => x.reshape([2, 3, 1])?.flatten_to(1),
        ReshapeInfer => x.reshape_infer(&[-1, 2]),
        ViewInfer => x.view_infer(&[-1, 2]),
        Slice => x.slice(&[
            TensorIndex::Ellipsis,
            TensorIndex::Slice {
                start: None,
                stop: None,
                step: -2,
            },
        ]),
        Get => x.get(1),
        TensordotAxes => x.tensordot_axes(&ones(&[3, 2])?, 1),
        RepeatInterleaveCounts => {
            x.repeat_interleave_counts(&Tensor::from_slice(&[1i64, 0, 2], 3, &CPU)?, 1)
        }
        LogSumExpDims => x.log_sum_exp_dims(&[-1], false),
        LogSumExpKeepdim => x.log_sum_exp_keepdim(&[0]),
        _ => panic!("missing executable Rust-only derivative case for {op:?}"),
    }
}

// Squaring gives even a linear operation a nonconstant cotangent. A severed
// reverse edge then fails the second directional difference.
fn verify(name: &str) -> Result<()> {
    use BackendOp::*;
    type Operation = fn(&Tensor) -> Result<Tensor>;
    let (op, method): (BackendOp, Operation) = match name {
        // Exercise the private scan adapters through the public transform.
        // A full two-row run visits the read, singleton and append paths.
        "Ops::element" | "Ops::singleton" | "Ops::append" => (
            match name {
                "Ops::element" => IndexSelect,
                "Ops::singleton" => Reshape,
                _ => IndexAdd,
            },
            |x| {
                let init = Tensor::zeros((), x.dtype(), x.device())?;
                let (_, ys) =
                    rivet_core::autograd::scan(|c, t| Ok((c.clone(), t.square()?)), &init, x)?;
                Ok(ys)
            },
        ),
        "to_dtype" => (Cast, |x| x.to_dtype(DType::F64)?.to_dtype(x.dtype())),
        "max_all" => (Max, Tensor::max_all),
        "min_all" => (Min, Tensor::min_all),
        "max_dims" => (Max, |x| x.max_dims(&[0, 1], true)),
        "min_dims" => (Min, |x| x.min_dims(&[0, 1], true)),
        "max_keepdim" => (Max, |x| x.max_keepdim(0)),
        "min_keepdim" => (Min, |x| x.min_keepdim(1)),
        "clamp_tensor" => (Clamp, |x| x.clamp_tensor(Some(&x.ones_like()?), None)),
        "prod_all" => (Prod, Tensor::prod_all),
        "prod_dims" => (Prod, |x| x.prod_dims(&[-1], true)),
        "prod_keepdim" => (Prod, |x| x.prod_keepdim(1)),
        "var_dims" => (Var, |x| x.var_dims(&[0, 1], true, 1)),
        "var_keepdim" => (Var, |x| x.var_keepdim(1)),
        "var_with_correction" => (Var, |x| x.var_with_correction(1, 0)),
        "var_mean_dims" => (VarMean, |x| x.var_mean_dims(&[0, 1], false, 0).map(|v| v.0)),
        "std_dims" => (Std, |x| x.std_dims(&[0, 1], true, 1)),
        "std_keepdim" => (Std, |x| x.std_keepdim(1)),
        "std_with_correction" => (Std, |x| x.std_with_correction(1, 0)),
        "std_mean_dims" => (StdMean, |x| x.std_mean_dims(&[0, 1], false, 0).map(|v| v.0)),
        "median_dims" => (Median, |x| x.median_dims(&[0, 1], true)),
        "median_with_indices_dims" => (MedianWithIndices, |x| {
            x.median_with_indices_dims(&[1, 0], true).map(|v| v.0)
        }),
        "quantile_dims" => (Quantile, |x| x.quantile_dims(0.3, &[0, 1], true)),
        "percentile_dims" => (Percentile, |x| x.percentile_dims(30., &[0, 1], true)),
        _ => {
            let op = name.parse()?;
            return check(op, |x| apply(op, x));
        }
    };
    check(op, method)
}

fn check(op: BackendOp, method: impl Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
    let input = Tensor::from_slice(&[0.6f64, 1.2, 1.5, 2., 2.25, 1.75], [2, 3], &CPU)?;
    let direction = Tensor::from_slice(&[0.7f64, 0.3, 0.4, 0.9, 0.8, 0.1], [2, 3], &CPU)?;
    let loss = |t: &Tensor| method(t)?.square()?.sum_all();
    let first = grad(loss);
    let projected = |t: &Tensor| first(t)?.mul(&direction.to_dtype(t.dtype())?)?.sum_all();
    let second = grad(projected);
    let step = 1e-5;
    let delta = direction.mul_scalar(step)?;
    let plus = input.add(&delta)?;
    let minus = input.sub(&delta)?;
    let d1 = (loss(&plus)?.to_scalar::<f64>()? - loss(&minus)?.to_scalar::<f64>()?) / (2. * step);
    let d2 = (projected(&plus)?.to_scalar::<f64>()? - projected(&minus)?.to_scalar::<f64>()?)
        / (2. * step);
    for (dtype, tol) in [(DType::F32, 2e-5), (DType::F64, 1e-8)] {
        let x = input.to_dtype(dtype)?;
        assert!(x.supports_backward(op, dtype));
        assert!(x.supports_backward_order(op, dtype, 1));
        assert!(x.supports_backward_order(op, dtype, 2));
        let project = |t: &Tensor, seed: &Tensor| {
            let (_, pb) = vjp(|v| method(v), t)?;
            pb.apply(seed)?.mul(&direction.to_dtype(dtype)?)?.sum_all()
        };
        let seed = method(&x)?.ones_like()?;
        let x_only = grad(|t| project(t, &seed))(&x)?;
        let seed_only = grad(|g| project(&x, g))(&seed)?;
        let both = grad_wrt(|p| project(&p[0], &p[1]), [0, 1])?(&[x.clone(), seed])?;
        for (value, reference) in both.iter().zip([&x_only, &seed_only]) {
            assert_eq!(
                value.to_dtype(DType::F64)?.to_vec::<f64>()?,
                reference.to_dtype(DType::F64)?.to_vec::<f64>()?
            );
        }
        let tangent = method(&plus)?
            .sub(&method(&minus)?)?
            .div_scalar(2. * step)?;
        assert_eq!(seed_only.shape(), tangent.shape());
        for (actual, reference) in seed_only
            .to_dtype(DType::F64)?
            .to_vec::<f64>()?
            .into_iter()
            .zip(tangent.to_vec::<f64>()?)
        {
            assert!(
                (actual - reference).abs() < tol * (1. + reference.abs()),
                "{op:?} {dtype:?} seed derivative: {actual} vs {reference}"
            );
        }
        let values = [first(&x)?, second(&x)?];
        for (order, (value, reference)) in values.into_iter().zip([d1, d2]).enumerate() {
            assert_eq!(value.shape(), x.shape());
            assert_eq!(value.dtype(), dtype);
            let actual = value
                .to_dtype(DType::F64)?
                .mul(&direction)?
                .sum_all()?
                .to_scalar::<f64>()?;
            assert!(
                reference.abs() > 1e-6 && (actual / reference - 1.).abs() < tol,
                "{op:?} {dtype:?} order {}: {actual} vs {reference}",
                order + 1
            );
        }
        assert!(!x.supports_backward_order(op, dtype, 0));
        for order in [3, 10, usize::MAX] {
            assert!(x.supports_backward_order(op, dtype, order));
        }
        let third = grad(|t| second(t)?.sum_all());
        let actual = third(&x)?.to_dtype(DType::F64)?.to_vec::<f64>()?;
        let shift = input.ones_like()?.mul_scalar(step)?;
        let reference = second(&input.add(&shift)?)?
            .sub(&second(&input.sub(&shift)?)?)?
            .div_scalar(2. * step)?;
        for (a, b) in actual.into_iter().zip(reference.to_vec::<f64>()?) {
            assert!(
                (a - b).abs() < 1e-5 * (1. + b.abs()),
                "{op:?} {dtype:?} third derivative {a} vs {b}"
            );
        }
    }
    for dtype in [DType::I64, DType::BF16, DType::F16] {
        assert!(!input.supports_backward_order(op, dtype, 1));
        assert!(!input.supports_backward_order(op, dtype, 2));
        assert!(
            matches!(first(&input.to_dtype(dtype)?),Err(Error::Autograd(e)) if e.kind==AutogradErrorKind::InvalidLeaf)
        );
    }
    Ok(())
}

#[test]
fn rust_only_derivatives_follow_the_inventory() -> Result<()> {
    for line in include_str!("../../fixtures/autograd_inventory.txt").lines() {
        let mut row = line.split_whitespace();
        if row.next() == Some("rust") && matches!(row.next(), Some("primitive" | "composite")) {
            for name in row {
                verify(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
        }
    }
    Ok(())
}
