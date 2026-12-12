#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{
        hessian, hessian_many, hessian_operator, hessian_outputs, hvp, hvp_many, jacfwd,
        jacfwd_many, jacobian, jacobian_operator, jacrev, jacrev_many,
    },
};

const CPU: Device = Device::Cpu;
const A: [f64; 6] = [1., 2., 3., -2., 0., 4.];
const B: [f64; 3] = [2., 1., -1.];

fn point() -> Result<[Tensor; 2]> {
    Ok([
        Tensor::from_slice(&A, [2, 3], &CPU)?,
        Tensor::from_slice(&B, 3, &CPU)?,
    ])
}

fn outputs(xs: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![xs[0].matmul(&xs[1])?.square()?])
}

#[test]
fn squared_matrix_vector_blocks_keep_output_then_each_parameter_axis() -> Result<()> {
    let xs = point()?;
    let budget = 2 * 9 * 9 * size_of::<f64>();
    assert!(hessian_outputs(outputs, &xs, 4, budget - 1).is_err());
    // u = Ab. For each row use D²(u²) = 2 Du Duᵀ + 2u D²u.
    // The only nonzero entries of D²u pair A[row,j] with b[j].
    let mut da = Vec::new();
    let mut db = Vec::new();
    let mut ab = Vec::new();
    let mut ba = Vec::new();
    for (row, coeff) in A.as_chunks::<3>().0.iter().enumerate() {
        let u = coeff.iter().zip(B).map(|(a, b)| a * b).sum::<f64>();
        let mixed = |i: usize, j: usize| {
            if i / 3 != row {
                return 0.;
            }
            2. * (B[i % 3] * coeff[j] + if i % 3 == j { u } else { 0. })
        };
        for i in 0..6 {
            da.push(if i / 3 == row { 2. * u * B[i % 3] } else { 0. });
            for j in 0..3 {
                ab.push(mixed(i, j));
            }
        }
        for (j, a) in coeff.iter().enumerate() {
            db.push(2. * u * a);
            for i in 0..6 {
                ba.push(mixed(i, j));
            }
        }
    }
    for chunk in [1, 4, 32] {
        for jac in [
            jacfwd_many(outputs, &xs, chunk)?,
            jacrev_many(outputs, &xs, chunk)?,
        ] {
            assert_eq!(jac[0][0].dims(), [2, 2, 3]);
            assert_eq!(jac[0][1].dims(), [2, 3]);
            assert_eq!(jac[0][0].to_vec::<f64>()?, da);
            assert_eq!(jac[0][1].to_vec::<f64>()?, db);
        }
        let h = hessian_outputs(outputs, &xs, chunk, budget)?;
        assert_eq!(h[0][0][0].dims(), [2, 2, 3, 2, 3]);
        assert_eq!(h[0][0][1].dims(), [2, 2, 3, 3]);
        assert_eq!(h[0][1][0].dims(), [2, 3, 2, 3]);
        assert_eq!(h[0][1][1].dims(), [2, 3, 3]);
        assert_eq!(h[0][0][1].to_vec::<f64>()?, ab);
        assert_eq!(h[0][1][0].to_vec::<f64>()?, ba);
    }
    Ok(())
}

#[test]
fn partial_jacobian_and_hessian_and_joint_product_agree_with_scalar_algebra() -> Result<()> {
    let xs = point()?;
    let fixed = |x: &Tensor| xs[0].matmul(x)?.square();
    for j in [
        jacobian(fixed)(&xs[1])?,
        jacrev(fixed)(&xs[1])?,
        jacfwd(fixed)(&xs[1])?,
    ] {
        assert_eq!(j.dims(), [2, 3]);
        assert_eq!(j.to_vec::<f64>()?, [2., 4., 6., 32., 0., -64.]);
    }
    let h = hessian(fixed)(&xs[1])?;
    assert_eq!(h.dims(), [2, 3, 3]);
    assert_eq!(
        h.to_vec::<f64>()?,
        [
            2., 4., 6., 4., 8., 12., 6., 12., 18., 8., 0., -16., 0., 0., 0., -16., 0., 32.
        ]
    );
    // Scaling both factors by t makes the scalar loss homogeneous of
    // degree four, so H(A,b)·(A,b) = 3 grad(loss).
    let action = hvp_many(|p| p[0].matmul(&p[1])?.square()?.sum_all(), &xs, &xs)?;
    assert_eq!(action[0].to_vec::<f64>()?, [12., 6., -6., -96., -48., 48.]);
    assert_eq!(action[1].to_vec::<f64>()?, [102., 12., -174.]);
    Ok(())
}

#[test]
fn large_rectangular_product_and_coupled_hvp_use_no_basis_rows() -> Result<()> {
    const N: usize = 65_537;
    let x = Tensor::full(1f64, [N, 2], &CPU)?;
    let v = Tensor::from_slice(&[2f64, -3.], 2, &CPU)?.broadcast_as([N, 2])?;
    let sum = |a: &Tensor| a.sum(1);
    let loss = |a: &Tensor| a.sum(1)?.square()?.sum_all();
    assert!(hessian_many(|a| loss(&a[0]), std::slice::from_ref(&x), 4, 1 << 30).is_err());
    let jac = jacobian_operator(sum, &x)?;
    let hes = hessian_operator(loss, &x)?;
    let (jv, js) = jac.apply_with_stats(std::slice::from_ref(&v))?;
    let (hv, hs) = hes.apply_with_stats(std::slice::from_ref(&v))?;
    for stats in [js, hs] {
        assert_eq!(stats.basis_rows, 0);
        assert!(stats.local_transposes.is_empty());
    }
    assert_eq!(jv[0].dims(), [N]);
    assert!(jv[0].to_vec::<f64>()?.iter().all(|&x| x == -1.));
    let jt = jac.transpose_one(&Tensor::full(4f64, N, &CPU)?)?;
    assert_eq!(jt.dims(), [N, 2]);
    assert!(jt.to_vec::<f64>()?.iter().all(|&x| x == 4.));
    for product in [&hv[0], &hes.transpose_one(&v)?, &hvp(loss, &x, &v)?] {
        assert_eq!(product.dims(), [N, 2]);
        assert!(product.to_vec::<f64>()?.iter().all(|&x| x == -2.));
    }
    Ok(())
}
