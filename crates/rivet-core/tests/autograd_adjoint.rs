#![cfg(feature = "autograd")]

use rivet_core::{
    ConvOptions, DType, Device, Pool2dOptions, Result, SpatialLayout, Tensor, TensorIndex,
    autograd::{grad, grad_wrt, vjp},
};

const CPU: Device = Device::Cpu;

fn check_adjoint(x: &Tensor, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
    // The projected adjoint is linear in the outer seed, even for repeated
    // indices. Use independent strided views for both inner and outer seeds.
    let h = Tensor::arange(0f64, x.elem_count() as f64, &CPU)?
        .reshape([x.dims()[1], x.dims()[0]])?
        .t()?;
    let expected = f(&h)?;
    let seed = Tensor::arange(0f64, 2. * expected.elem_count() as f64, &CPU)?
        .reshape([expected.elem_count(), 2])?
        .get_on_dim(1, 1)?
        .reshape(expected.shape())?;
    let actual = grad(|g| vjp(&f, x)?.1.apply(g)?.mul(&h)?.sum_all())(&seed)?;
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.to_vec::<f64>()?, expected.to_vec::<f64>()?);
    Ok(())
}

#[test]
fn selection_adjoint_recovers_noncontiguous_coordinates() -> Result<()> {
    let x = Tensor::arange(1f64, 13., &CPU)?.reshape([4, 3])?.t()?;
    let indices = Tensor::from_slice(&[2i64, 3, 2, 0, 0, 3], [3, 2], &CPU)?.t()?;
    check_adjoint(&x, |t| t.index_select(&indices.get(0)?, 0))?;
    check_adjoint(&x, |t| t.gather(&indices, 1))?;
    check_adjoint(&x, |t| t.narrow(1, 2, 2))?;
    check_adjoint(&x, |t| t.narrow(1, 4, 0))?;
    check_adjoint(&x, |t| {
        t.slice(&[
            TensorIndex::Ellipsis,
            TensorIndex::Slice {
                start: None,
                stop: None,
                step: -2,
            },
        ])
    })?;
    check_adjoint(&x, |t| t.unfold(1, 2, 1))?;
    check_adjoint(&x, |t| t.diagonal(1, 0, 1))?;
    check_adjoint(&x, |t| {
        t.index_select(&Tensor::zeros(0, DType::I64, &CPU)?, 0)
    })
}

fn check_hessian(loss: impl Fn(&[Tensor]) -> Result<Tensor>, args: &[Tensor]) -> Result<()> {
    let positions = (0..args.len()).collect::<Vec<_>>();
    let directions = args
        .iter()
        .enumerate()
        .map(|(j, t)| {
            Tensor::from_exact_iter(
                (0..t.elem_count()).map(|i| (i as f64 + j as f64 * 1.5).cos()),
                t.shape(),
                &CPU,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let df = grad_wrt(loss, &positions)?;
    let projection = |xs: &[Tensor]| {
        let mut sum = Tensor::full(0f64, (), &CPU)?;
        for (g, d) in df(xs)?.iter().zip(&directions) {
            sum = sum.add(&g.mul(d)?.sum_all()?)?;
        }
        Ok(sum)
    };
    let hv = grad_wrt(projection, &positions)?(args)?;
    assert_eq!(hv.len(), args.len());
    let shifted = |step| {
        let inputs = args
            .iter()
            .zip(&directions)
            .map(|(x, d)| x.add(&d.affine(step, 0.)?))
            .collect::<Result<Vec<_>>>()?;
        df(&inputs)
    };
    for h in [1e-5, 1e-6] {
        let plus = shifted(h)?;
        let minus = shifted(-h)?;
        for (i, actual) in hv.iter().enumerate() {
            assert_eq!(actual.shape(), args[i].shape());
            assert!(!actual.requires_grad());
            let expected = plus[i].sub(&minus[i])?.div_scalar(2. * h)?;
            for (a, b) in actual
                .to_vec::<f64>()?
                .into_iter()
                .zip(expected.to_vec::<f64>()?)
            {
                assert!(
                    (a - b).abs() < 1e-7 + 1e-5 * b.abs(),
                    "position {i}, {a} != {b}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn normalization_hessian_includes_broadcast_parameters() -> Result<()> {
    let args = [
        Tensor::arange(-6f64, 6., &CPU)?
            .reshape([2, 3, 2])?
            .transpose(1, 2)?,
        Tensor::from_slice(&[2., -0.5, 1.], [1, 3], &CPU)?,
        Tensor::from_slice(&[1., -1.], [2, 1], &CPU)?,
    ];
    check_hessian(
        |p| {
            p[0].layer_norm(&[2, 3], Some(&p[1]), Some(&p[2]), 0.25)?
                .square()?
                .sum_all()
        },
        &args,
    )?;
    check_hessian(
        |p| {
            p[0].rms_norm(&[2, 3], Some(&p[1]), 0.25)?
                .square()?
                .sum_all()
        },
        &args[..2],
    )
}

#[test]
fn tiny_epsilon_at_zero_preserves_odd_symmetry() -> Result<()> {
    for (dtype, eps, scale) in [
        (DType::F32, 1e-40, 1.),
        (DType::F32, 1e-100, 1e-20),
        (DType::F64, 1e-300, 1e100),
    ] {
        let x = Tensor::zeros(2, dtype, &CPU)?;
        let h = Tensor::from_slice(&[1f64, -1.], 2, &CPU)?.to_dtype(dtype)?;
        let g = h.affine(scale, 0.)?;
        for center in [true, false] {
            let df = grad(|t| {
                let z = if center {
                    t.layer_norm(&[2], None, None, eps)?
                } else {
                    t.rms_norm(&[2], None, eps)?
                };
                z.mul(&g)?.sum_all()
            });
            let hv = grad(|t| df(t)?.dot(&h))(&x)?;
            assert_eq!(hv.to_dtype(DType::F64)?.to_vec::<f64>()?, [0., 0.]);
        }
    }
    Ok(())
}

#[test]
fn grouped_channels_last_convolution_hessian() -> Result<()> {
    for transpose in [false, true] {
        let options = ConvOptions {
            stride: [2],
            dilation: [2],
            padding: [1],
            output_padding: [usize::from(transpose)],
            groups: 2,
            layout: SpatialLayout::ChannelsLast,
        };
        let args = [
            Tensor::arange(-5f64, 5., &CPU)?.reshape([2, 5])?.t()?,
            Tensor::arange(-4f64, 4., &CPU)?.reshape(if transpose {
                [2, 2, 2]
            } else {
                [4, 1, 2]
            })?,
            Tensor::from_slice(&[0.25f64, -1., 0., 0.5], 4, &CPU)?,
        ];
        check_hessian(
            |p| {
                let y = if transpose {
                    p[0].conv_transpose1d(&p[1], Some(&p[2]), options)?
                } else {
                    p[0].conv1d(&p[1], Some(&p[2]), options)?
                };
                y.square()?.sum_all()
            },
            &args,
        )?;
    }
    Ok(())
}

#[test]
fn pool_hessian_and_fixed_winner_selection() -> Result<()> {
    let x = Tensor::arange(1f64, 13., &CPU)?.reshape([1, 3, 4])?;
    let opts = Pool2dOptions {
        stride: [1, 1],
        padding: [1, 1],
        ..Pool2dOptions::new([2, 2])
    };
    for include_pad in [true, false] {
        check_hessian(
            |p| p[0].avg_pool2d(opts, include_pad)?.square()?.sum_all(),
            std::slice::from_ref(&x),
        )?;
    }
    check_hessian(
        |p| {
            p[0].adaptive_avg_pool2d([4, 3], SpatialLayout::ChannelsFirst)?
                .square()?
                .sum_all()
        },
        std::slice::from_ref(&x),
    )?;
    let ones = Tensor::ones([1, 2, 2], DType::F64, &CPU)?;
    let direction = Tensor::arange(1f64, 5., &CPU)?.reshape([1, 2, 2])?;
    for adaptive in [true, false] {
        let f = |t: &Tensor| {
            if adaptive {
                t.adaptive_max_pool2d([1, 1], SpatialLayout::ChannelsFirst)
            } else {
                t.max_pool2d(Pool2dOptions::new([2, 2]))
            }
        };
        let selected =
            grad(|seed| vjp(f, &ones)?.1.apply(seed)?.mul(&direction)?.sum_all())(&f(&ones)?)?;
        assert_eq!(selected.to_vec::<f64>()?, [1.]);
    }
    Ok(())
}
