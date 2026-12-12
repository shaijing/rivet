#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, Result, Shape, Tensor,
    autograd::{grad, jvp, jvp_many, vjp, vjp_many},
};

const CPU: Device = Device::Cpu;

fn tensor(values: &[f64], shape: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
    Tensor::from_slice(values, shape, &CPU)?.to_dtype(dtype)
}

fn check(t: &Tensor, expected: &[f64]) -> Result<()> {
    assert_eq!(t.to_dtype(DType::F64)?.to_vec::<f64>()?, expected);
    Ok(())
}

#[test]
fn rank_updates_project_the_addend_and_keep_both_factor_positions() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = tensor(&[2., 3.], 2, dtype)?;
        let y = tensor(&[4., 5.], 2, dtype)?;
        let u = tensor(&[1., -2.], 2, dtype)?;
        let v = tensor(&[-2., 1.], 2, dtype)?;
        let seed = tensor(&[1., 2., 3., 4.], [2, 2], dtype)?;
        for upper in [true, false] {
            let c = tensor(&[1., 2., f64::NAN, 3.], [2, 2], dtype)?;
            let c = if upper { c } else { c.t()? };
            let expected_c = if upper {
                [3., 15., 0., 12.]
            } else {
                [3., 0., 15., 12.]
            };
            let rank1 = |p: &[Tensor]| Ok(vec![p[0].symmetric_rank1_update(&p[1], 2., 3., upper)?]);
            let inputs = [c.clone(), x.clone()];
            let (_, dy) = jvp_many(rank1, &inputs, &[c.clone(), u.clone()])?;
            check(&dy[0], &[11., 4., 4., -15.])?;
            let g = vjp_many(rank1, &inputs)?
                .1
                .apply(std::slice::from_ref(&seed))?;
            check(&g[0], &expected_c)?;
            check(&g[1], &[38., 68.])?;
            let rank2 = |p: &[Tensor]| {
                Ok(vec![
                    p[0].symmetric_rank2_update(&p[1], &p[2], 2., 3., upper)?,
                ])
            };
            let inputs = [c.clone(), x.clone(), y.clone()];
            let (_, dy) = jvp_many(rank2, &inputs, &[c.clone(), u.clone(), v.clone()])?;
            check(&dy[0], &[3., -8., -8., -19.])?;
            let g = vjp_many(rank2, &inputs)?
                .1
                .apply(std::slice::from_ref(&seed))?;
            check(&g[0], &expected_c)?;
            check(&g[1], &[66., 120.])?;
            check(&g[2], &[38., 68.])?;
            let repeated = |t: &Tensor| c.symmetric_rank2_update(t, t, 2., 3., upper);
            check(&vjp(repeated, &x)?.1.apply(&seed)?, &[76., 136.])?;
        }
    }
    Ok(())
}

#[test]
fn rank2k_input_transpose_and_noncontiguous_factors() -> Result<()> {
    let seed = tensor(&[1., 2., 3., 4.], [2, 2], DType::F64)?;
    for transposed in [false, true] {
        let orient = |t: Tensor| if transposed { t.t() } else { Ok(t) };
        let a = orient(tensor(&[1., 2., 3., -2., -1., 0.], [2, 3], DType::F64)?)?;
        let b = orient(tensor(&[3., 4., 5., 2., 1., 0.], [2, 3], DType::F64)?)?;
        let f = |p: &[Tensor]| {
            Ok(vec![seed.symmetric_rank2k_update(
                &p[0], &p[1], transposed, 0.5, 0., true,
            )?])
        };
        let inputs = [a, b];
        let (y, dy) = jvp_many(f, &inputs, &inputs)?;
        assert!(dy[0].all_close(&y[0].mul_scalar(2f64)?, 0., 0., false)?);
        let g = vjp_many(f, &inputs)?.1.apply(std::slice::from_ref(&seed))?;
        check(&orient(g[0].clone())?, &[8., 6.5, 5., 15.5, 14., 12.5])?;
        check(&orient(g[1].clone())?, &[-4., -0.5, 3., -5.5, 1., 7.5])?;
    }
    Ok(())
}

#[test]
fn ignored_values_and_zero_inner_dimension_do_not_propagate_nan() -> Result<()> {
    for (dtype, zero) in [(DType::F64, 0.), (DType::F32, 1e-55)] {
        let nan = |shape: [usize; 2]| Tensor::full(f64::NAN, shape, &CPU)?.to_dtype(dtype);
        let c = nan([2, 2])?;
        let x = nan([2, 3])?;
        let f = |p: &[Tensor]| {
            Ok(vec![p[0].symmetric_rank2k_update(
                &p[1], &p[1], false, zero, zero, true,
            )?])
        };
        let inputs = [c.clone(), x.clone()];
        let (value, dy) = jvp_many(f, &inputs, &inputs)?;
        let g = vjp_many(f, &inputs)?.1.apply(std::slice::from_ref(&c))?;
        for t in value.iter().chain(&dy).chain(&g) {
            check(t, &vec![0.; t.elem_count()])?;
        }
        let empty = nan([2, 0])?;
        let dc = grad(|t| {
            t.symmetric_rank2k_update(&empty, &empty, false, f64::NAN, 1., false)?
                .sum_all()
        })(&c)?;
        check(&dc, &[1., 0., 2., 1.])?;
        let copy = |t: &Tensor| t.matrix_copy(true, zero);
        let (value, dy) = jvp(copy, &x, &x)?;
        assert_eq!(value.dims(), [3, 2]);
        check(&value, &[0.; 6])?;
        check(&dy, &[0.; 6])?;
        check(&vjp(copy, &x)?.1.apply(&x.t()?)?, &[0.; 6])?;
    }
    Ok(())
}
