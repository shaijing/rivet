#![cfg(feature = "autograd")]
use rivet_core::{
    DType, Device, Result, Tensor,
    autograd::{grad, jvp, jvp_many, vjp_many},
};

const CPU: Device = Device::Cpu;
fn matrix(values: &[f64], rows: usize) -> Result<Tensor> {
    Tensor::from_slice(values, [rows, values.len() / rows], &CPU)
}
fn close(x: &Tensor, y: &Tensor) -> Result<()> {
    assert_eq!(x.dims(), y.dims());
    assert!(
        x.all_close(y, 1e-9, 1e-10, false)?,
        "{:?} != {:?}",
        x.to_vec::<f64>()?,
        y.to_vec::<f64>()?
    );
    Ok(())
}

#[test]
fn jordan_block_matrix_functions_and_derivatives() -> Result<()> {
    let x = matrix(&[2., 4., 0., 2.], 2)?;
    let id = Tensor::eye(2, 2, 0, DType::F64, &CPU)?;
    let (value, dy) = jvp(Tensor::matrix_exp, &x, &id)?;
    close(
        &value,
        &matrix(&[1., 4., 0., 1.], 2)?.mul_scalar(2f64.exp())?,
    )?;
    close(&dy, &value)?;
    for n in [-3, -1, 0, 1, 4, 17] {
        let (value, dy) = jvp(|a| a.matrix_power(n), &x, &x)?;
        let expected = matrix(&[1., 2. * n as f64, 0., 1.], 2)?.mul_scalar(2f64.powi(n as i32))?;
        close(&value, &expected)?;
        close(&dy, &expected.mul_scalar(n as f64)?)?;
    }
    let zero = Tensor::zeros([2, 2], DType::F64, &CPU)?;
    assert!(zero.matrix_power(-1).is_err());
    close(&grad(|a| a.matrix_power(0)?.sum_all())(&zero)?, &zero)?;
    Ok(())
}

#[test]
fn reduced_factors_reconstruct_rectangular_inputs_and_linearized_identity() -> Result<()> {
    let a = matrix(&[1., 2., 4., -2., 0., 3.], 3)?;
    for x in [a.clone(), a.t()?] {
        let (q, r) = x.qr()?;
        close(&q.matmul(&r)?, &x)?;
        close(
            &q.t()?.matmul(&q)?,
            &Tensor::eye(2, 2, 0, DType::F64, &CPU)?,
        )?;
        assert!(r.diag(0)?.to_vec1::<f64>()?.iter().all(|&v| v > 0.));
        let (p, l, u) = x.lu()?;
        close(&p.matmul(&l)?.matmul(&u)?, &x)?;
        let pinv = x.pinv()?;
        close(&x.matmul(&pinv)?.matmul(&x)?, &x)?;
        let rhs = Tensor::ones(x.dims()[0], DType::F64, &CPU)?;
        close(&x.lstsq(&rhs)?, &pinv.mv(&rhs)?)?;
        let v = x.ones_like()?;
        for kind in 0..3 {
            let reconstruct = |t: &Tensor| match kind {
                0 => {
                    let (q, r) = t.qr()?;
                    q.matmul(&r)
                }
                1 => {
                    let (p, l, u) = t.lu()?;
                    p.matmul(&l)?.matmul(&u)
                }
                _ => {
                    let (u, s, vh) = t.svd()?;
                    u.broadcast_mul(&s)?.matmul(&vh)
                }
            };
            let (y, dy) = jvp(reconstruct, &x, &v)?;
            close(&y, &x)?;
            close(&dy, &v)?;
            close(&grad(|t| reconstruct(t)?.sum_all())(&x)?, &v)?;
        }
    }
    Ok(())
}

#[test]
fn diagonal_input_still_has_offdiagonal_vector_sensitivity() -> Result<()> {
    let d = matrix(&[0., 0., 1., 0.], 2)?;
    let x = matrix(&[2., f64::NAN, 0., 5.], 2)?;
    let f = |t: &Tensor| Ok(t.eigh(false)?.1);
    let (q, dq) = jvp(f, &x, &d)?;
    close(&q, &Tensor::eye(2, 2, 0, DType::F64, &CPU)?)?;
    close(&dq, &matrix(&[0., 1. / 3., -1. / 3., 0.], 2)?)?;
    let a = matrix(&[3., 0., 0., 1.], 2)?;
    let svd = |inputs: &[Tensor]| {
        let (u, s, vh) = inputs[0].svd()?;
        Ok(vec![u, s, vh])
    };
    let (_, derivatives) = jvp_many(svd, std::slice::from_ref(&a), std::slice::from_ref(&d))?;
    close(&derivatives[0], &matrix(&[0., -3. / 8., 3. / 8., 0.], 2)?)?;
    close(&derivatives[1], &Tensor::zeros(2, DType::F64, &CPU)?)?;
    close(&derivatives[2], &matrix(&[0., 1. / 8., -1. / 8., 0.], 2)?)?;
    let (_, pull) = vjp_many(svd, &[a])?;
    let g = pull.apply(&[d.clone(), Tensor::zeros(2, DType::F64, &CPU)?, d])?;
    assert!((g[0].to_vec::<f64>()?[2] - 0.25).abs() < 1e-12);
    Ok(())
}

#[test]
fn degenerate_spectra_and_rank_loss_are_explicit() -> Result<()> {
    let eye = Tensor::eye(3, 3, 0, DType::F64, &CPU)?;
    assert_eq!(eye.eigvalsh(false)?.to_vec1::<f64>()?, [1.; 3]);
    assert_eq!(eye.svdvals()?.to_vec1::<f64>()?, [1.; 3]);
    assert!(eye.require_grad()?.eigh(false).is_err());
    assert!(eye.require_grad()?.svd().is_err());
    let x = matrix(&[1., 2., 2., 4.], 2)?;
    assert!(x.qr().is_err() && x.lu().is_err() && x.require_grad()?.pinv().is_err());
    close(&x.pinv()?, &x.mul_scalar(0.04f64)?)?;
    close(
        &x.lstsq(&Tensor::eye(2, 2, 0, DType::F64, &CPU)?)?,
        &x.pinv()?,
    )?;
    assert!(x.require_grad()?.svd().is_err());
    assert!(x.svdvals()?.to_vec1::<f64>()?[1] < 1e-12);
    Ok(())
}

#[test]
fn general_real_eigenpairs_check_residual_and_reject_complex_or_defective() -> Result<()> {
    let a = matrix(&[1., 0.3, 0.1, 0., 2., -0.4, 0., 0., 4.], 3)?;
    let f = |xs: &[Tensor]| {
        let (w, v) = xs[0].eig()?;
        Ok(vec![w, v])
    };
    let d = matrix(&[0., 1., 0., -1., 0., 1., 1., 0., 0.], 3)?;
    let (ys, dy) = jvp_many(f, std::slice::from_ref(&a), std::slice::from_ref(&d))?;
    close(&ys[0], &Tensor::from_slice(&[1f64, 2., 4.], 3, &CPU)?)?;
    close(&a.matmul(&ys[1])?, &ys[1].broadcast_mul(&ys[0])?)?;
    let h = 1e-6;
    let step = d.mul_scalar(h)?;
    let p = f(&[a.add(&step)?])?;
    let m = f(&[a.sub(&step)?])?;
    for i in 0..2 {
        assert!(dy[i].all_close(&p[i].sub(&m[i])?.div_scalar(2. * h)?, 1e-6, 1e-8, false)?);
    }
    let seeds = [Tensor::ones(3, DType::F64, &CPU)?, d.clone()];
    let adj = vjp_many(f, &[a])?.1.apply(&seeds)?;
    let lhs = dy[0]
        .mul(&seeds[0])?
        .sum_all()?
        .add(&dy[1].mul(&d)?.sum_all()?)?;
    close(&lhs, &adj[0].mul(&d)?.sum_all()?)?;
    assert!(matrix(&[0., 1., -1., 0.], 2)?.eig().is_err());
    assert!(matrix(&[1., 1., 0., 1.], 2)?.eig().is_err());
    Ok(())
}

#[test]
fn a_small_offdiagonal_can_rotate_nearly_repeated_eigenvectors() -> Result<()> {
    let gap = 2f64.powi(-46);
    let a = matrix(&[1., gap / 4., gap / 4., 1. + gap], 2)?;
    let (_, vectors) = a.eigh(false)?;
    let (s, c) = (0.5 * 0.5f64.atan()).sin_cos();
    close(&vectors, &matrix(&[c, s, -s, c], 2)?)?;
    let (_, live) = a.require_grad()?.eigh(false)?;
    close(&live.detach(), &vectors)
}
