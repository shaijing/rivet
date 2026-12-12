#![cfg(feature = "autograd")]

use rivet_core::{
    Device, Result, Tensor,
    autograd::{grad, hessian, hvp, sgd_step, value_and_grad_wrt, value_and_grad_wrt_with_aux},
};

const CPU: Device = Device::Cpu;

fn scalar(x: f64) -> Result<Tensor> {
    Tensor::full(x, (), &CPU)
}

fn close(actual: &Tensor, expected: &[f64]) -> Result<()> {
    let values = actual.to_vec::<f64>()?;
    assert_eq!(values.len(), expected.len());
    for (i, (&v, &reference)) in values.iter().zip(expected).enumerate() {
        let tolerance = 1e-12 * (1. + reference.abs());
        assert!(
            (v - reference).abs() <= tolerance,
            "element {i}: {v} != {reference}"
        );
    }
    Ok(())
}

#[test]
fn pinn_derivatives_include_the_spatial_second_derivative() -> Result<()> {
    let objective = |p: &[Tensor]| {
        let u = |t: &Tensor| p[0].mul(&t.powf(3.)?);
        let t = &p[1];
        grad(grad(u))(t)?.add(&u(t)?)?.square()
    };
    let (loss, gradients) = value_and_grad_wrt(objective, [0, 1])?(&[scalar(2.)?, scalar(0.5)?])?;
    // u_tt + u = a (6t + t³), so the residual is 6.25.
    close(&loss, &[6.25 * 6.25])?;
    close(&gradients[0], &[2. * 6.25 * 3.125])?;
    close(&gradients[1], &[2. * 6.25 * 13.5])
}

#[test]
fn curvature_penalty_keeps_the_direction_live() -> Result<()> {
    let quartic = |x: &Tensor| x.powf(4.);
    let regularizer = |p: &[Tensor]| {
        let h = hessian(quartic)(&p[0])?;
        let action = hvp(quartic, &p[0], &p[1])?;
        h.square()?.add(&action.square()?)
    };
    let (penalty, gradients) =
        value_and_grad_wrt(regularizer, [0, 1])?(&[scalar(2.)?, scalar(0.5)?])?;
    // H² + (Hv)² = 144 x⁴ (1 + v²).
    close(&penalty, &[2880.])?;
    close(&gradients[0], &[5760.])?;
    close(&gradients[1], &[2304.])
}

#[test]
fn five_updates_preserve_initial_parameter_and_all_hypergradients() -> Result<()> {
    let initial = [1., 0.1, 0.5, 0.2];
    let parameters = initial
        .into_iter()
        .map(|x| scalar(x)?.require_grad())
        .collect::<Result<Vec<_>>>()?;
    let objective = |p: &[Tensor]| {
        let mut w = p[0].clone();
        let mut velocity = w.zeros_like()?;
        let inner = grad(|z| z.sub_scalar(3f64)?.square()?.mul_scalar(0.5f64));
        for _ in 0..5 {
            let gradient = inner(&w)?;
            (w, velocity) = sgd_step(
                &w,
                &gradient,
                &p[1],
                Some(&velocity),
                Some(&p[2]),
                Some(&p[3]),
            )?;
        }
        let validation = w.add_scalar(1f64)?.square()?.mul_scalar(0.5f64)?;
        Ok((validation, (w, velocity)))
    };
    let ((loss, (final_w, velocity)), gradients) =
        value_and_grad_wrt_with_aux(objective, [0, 1, 2, 3])?(&parameters)?;
    // Compute independent scalar sensitivities, in the order w0, lr, mu, decay.
    // dv' = mu dv + v dmu + (1 + decay) dw + w ddecay
    // dw' = dw - lr dv' - v' dlr
    let [mut w, lr, mu, decay] = initial;
    let mut v = 0.;
    let mut dw = [1., 0., 0., 0.];
    let mut dv = [0.; 4];
    for _ in 0..5 {
        let next = mu * v + (1. + decay) * w - 3.;
        for i in 0..4 {
            dv[i] = mu * dv[i] + (1. + decay) * dw[i] + [0., 0., v, w][i];
            dw[i] -= lr * dv[i] + [0., next, 0., 0.][i];
        }
        v = next;
        w -= lr * v;
    }
    close(&final_w, &[w])?;
    close(&velocity, &[v])?;
    close(&loss, &[0.5 * (w + 1.).powi(2)])?;
    assert_eq!(gradients.len(), 4);
    for (i, g) in gradients.iter().enumerate() {
        close(g, &[(w + 1.) * dw[i]])?;
        assert_eq!(parameters[i].detach().to_scalar::<f64>()?, initial[i]);
        assert!(parameters[i].grad()?.is_none());
    }
    Ok(())
}

// Same F64 workloads and inputs as bench/autograd_applications.py, where
// independent JAX and PyTorch implementations also evaluate each gradient.
fn vector(values: &[f64]) -> Result<Tensor> {
    Tensor::from_slice(values, values.len(), &CPU)
}

#[test]
fn poisson_network_learns_amplitudes_frequencies_and_phases() -> Result<()> {
    use std::f64::consts::PI;
    let grid = [0.25, 0.5, 0.75];
    let x = Tensor::from_slice(&grid, [3, 1], &CPU)?;
    let forcing = Tensor::from_slice(&grid.map(|t| PI * PI * (PI * t).sin()), [3, 1], &CPU)?;
    let ends = Tensor::from_slice(&[0f64, 1.], [2, 1], &CPU)?;
    let params = [
        vector(&[1., -0.5])?,
        vector(&[2., 3.])?,
        vector(&[0.25, -0.25])?,
    ];
    let objective = |p: &[Tensor]| {
        let network = |t: &Tensor| {
            let hidden = p[1].broadcast_mul(t)?.broadcast_add(&p[2])?.sin()?;
            p[0].broadcast_mul(&hidden)?.sum(1)
        };
        // Each output row depends only on the corresponding spatial point.
        let slope = grad(|t| network(t)?.sum_all());
        let laplacian = grad(|t| slope(t)?.sum_all())(&x)?;
        let residual = laplacian.neg()?.sub(&forcing)?;
        let boundary = network(&ends)?.square()?.mean_all()?.mul_scalar(0.5f64)?;
        residual.square()?.mean_all()?.add(&boundary)
    };
    let (loss, gradients) = value_and_grad_wrt(objective, [0, 1, 2])?(&params)?;
    // -u''(t) = sum_j a_j w_j² sin(w_j t + b_j).
    close(&loss, &[66.4505377980103])?;
    close(&gradients[0], &[-56.274987842492514, -116.19579441324801])?;
    close(&gradients[1], &[-61.66589575715897, 41.320573966857445])?;
    close(&gradients[2], &[-17.81774369308259, 17.798844495416795])
}

fn regression() -> Result<(Tensor, Tensor, Tensor)> {
    let a = Tensor::from_slice(&[1f64, -1., 0.5, 2., -1., 0.5], [3, 2], &CPU)?;
    Ok((a, vector(&[1., 0.5, -0.5])?, vector(&[0.25, -0.75])?))
}

#[test]
fn quartic_regression_dense_and_directional_regularization() -> Result<()> {
    let (a, b, w) = regression()?;
    let d = vector(&[-1.5, 0.25])?;
    let energy = |t: &Tensor| {
        let quartic = a.mv(t)?.sub(&b)?.powf(4.)?.sum_all()?.mul_scalar(0.25f64)?;
        quartic.add(&t.square()?.sum_all()?.mul_scalar(0.05f64)?)
    };
    let regularizer = |p: &[Tensor]| {
        let h = hessian(energy)(&p[0])?;
        let action = hvp(energy, &p[0], &p[1])?;
        let loss = energy(&p[0])?
            .add(&h.square()?.sum_all()?.mul_scalar(0.02f64)?)?
            .add(&action.square()?.sum_all()?.mul_scalar(0.03f64)?)?;
        Ok((loss, (h, action)))
    };
    let ((loss, (h, action)), gradients) =
        value_and_grad_wrt_with_aux(regularizer, [0, 1])?(&[w, d.clone()])?;
    // H = 3 Aᵀ diag((Aw-b)²) A + 0.1 I. The following fractions come
    // from differentiating this matrix polynomial in w and d.
    close(&h, &[2.78359375, 10.5234375, 10.5234375, 42.29921875])?;
    close(&action, &[-1.54453125, -5.2103515625])?;
    assert!(h.mv(&d)?.all_close(&action, 1e-13, 1e-13, false)?);
    close(&loss, &[23265999071. / 524288000.])?;
    close(
        &gradients[0],
        &[-772788777. / 16384000., -6189436943. / 32768000.],
    )?;
    close(
        &gradients[1],
        &[-581273091. / 163840000., -4652680713. / 327680000.],
    )
}

#[test]
fn five_step_least_squares_meta_learning() -> Result<()> {
    let (a, b, w) = regression()?;
    let valid = Tensor::from_slice(&[0.5f64, 1., 1., -0.5], [2, 2], &CPU)?;
    let target = vector(&[0.25, -1.])?;
    let training_grad = grad(|t| a.mv(t)?.sub(&b)?.square()?.sum_all()?.mul_scalar(0.5f64));
    let objective = |p: &[Tensor]| {
        let mut param = p[0].clone();
        let mut velocity = None;
        for _ in 0..5 {
            let (next, buffer) = sgd_step(
                &param,
                &training_grad(&param)?,
                &p[1],
                velocity.as_ref(),
                Some(&p[2]),
                Some(&p[3]),
            )?;
            param = next;
            velocity = Some(buffer);
        }
        let error = valid.mv(&param)?.sub(&target)?;
        let loss = error.square()?.sum_all()?.mul_scalar(0.5f64)?;
        Ok((loss, (param, velocity.expect("five steps"))))
    };
    let params = [w, scalar(0.1)?, scalar(0.5)?, scalar(0.2)?];
    let ((loss, (final_w, velocity)), gradients) =
        value_and_grad_wrt_with_aux(objective, [0, 1, 2, 3])?(&params)?;
    // Independent forward sensitivities use the scalar recurrence above
    // with (AᵀA + decay I) dw replacing (1 + decay) dw.
    close(&final_w, &[0.7494037112039063, 0.08134934209140625])?;
    close(&velocity, &[-0.7275625479765625, 0.9990528868984375])?;
    close(&loss, &[1.481106014375421])?;
    close(&gradients[0], &[-0.12692297068431185, 0.05581727170871606])?;
    close(&gradients[1], &[7.262898686824536])?;
    close(&gradients[2], &[0.8026106416911265])?;
    close(&gradients[3], &[-0.3277545117270234])
}
