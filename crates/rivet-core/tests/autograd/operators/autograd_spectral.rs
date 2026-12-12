#![cfg(feature = "autograd")]

use rivet_core::{
    DType, Device, FftNorm, Result, StftOptions, Tensor,
    autograd::{grad, no_grad, vjp},
};
const CPU: Device = Device::Cpu;
const NORMS: [FftNorm; 3] = [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho];

fn sample(shape: &[usize], dtype: DType) -> Result<Tensor> {
    let count = shape.iter().product::<usize>();
    let mut dims = shape.to_vec();
    dims.reverse();
    let axes = (0..shape.len()).rev().collect::<Vec<_>>();
    Tensor::from_exact_iter(
        (0..count).map(|i| ((i as f64 + 1.) * 1.234).sin()),
        dims,
        &CPU,
    )?
    .to_dtype(dtype)?
    .permute(&axes)
}

fn inner(a: &Tensor, b: &Tensor) -> Result<f64> {
    assert_eq!(a.dims(), b.dims());
    assert_eq!(a.dtype(), b.dtype());
    let x = a.to_dtype(DType::F64)?.to_vec::<f64>()?;
    let y = b.to_dtype(DType::F64)?.to_vec::<f64>()?;
    Ok(x.into_iter().zip(y).map(|(x, y)| x * y).sum())
}

fn close(lhs: f64, rhs: f64, dtype: DType) {
    let tol = if dtype == DType::F64 { 1e-10 } else { 5e-5 };
    assert!(
        (lhs - rhs).abs() <= tol * (1. + rhs.abs()),
        "{lhs} != {rhs}"
    );
}

#[test]
fn fft_family_real_inner_product_adjoint() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let real = sample(&[3, 4], dtype)?;
        let pairs = sample(&[3, 4, 2], dtype)?;
        for n in [1, 2, 3, 4, 5, 6, 9] {
            for norm in NORMS {
                for (input, op) in [
                    (
                        &real,
                        Tensor::fft as fn(&Tensor, isize, Option<usize>, FftNorm) -> Result<Tensor>,
                    ),
                    (&real, Tensor::rfft),
                    (&pairs, Tensor::fft_complex),
                    (&pairs, Tensor::ifft),
                    (&pairs, Tensor::irfft),
                ] {
                    for axis in [0, -1] {
                        let (y, pullback) = vjp(|x| op(x, axis, Some(n), norm), input)?;
                        let seed = sample(y.dims(), dtype)?;
                        let dx = pullback.apply(&seed)?;
                        close(inner(&y, &seed)?, inner(input, &dx)?, dtype);
                        assert!(!dx.requires_grad());
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn irfft_removes_self_conjugate_imaginary_components_only() -> Result<()> {
    // The first sample sees weight 1 from DC, 2 from pairs and 1
    // from the Nyquist frequency for even n. Excess bins have weight 0.
    let input = Tensor::zeros([5, 2], DType::F64, &CPU)?.require_grad()?;
    for n in [4usize, 5] {
        let y = input.irfft(-1, Some(n), FftNorm::Forward)?;
        let seed =
            Tensor::from_exact_iter((0..n).map(|i| if i == 0 { 1f64 } else { 0. }), n, &CPU)?;
        y.backward_with(&seed)?;
        let dx = input.grad()?.unwrap().to_vec::<f64>()?;
        let last = if n == 4 { 1. } else { 2. };
        assert_eq!(dx, [1., 0., 2., 0., last, 0., 0., 0., 0., 0.]);
        input.zero_grad()?;
    }
    Ok(())
}

#[test]
fn stft_is_linear_in_each_operand() -> Result<()> {
    let x = sample(&[2, 3, 8], DType::F64)?.require_grad()?;
    let w = Tensor::from_slice(&[1., 0., 2., 0., 3.], 5, &CPU)?
        .narrow(0, 1, 3)?
        .require_grad()?;
    for n in [3, 4, 5, 6] {
        for center in [true, false] {
            for onesided in [true, false] {
                let opts = StftOptions {
                    n_fft: n,
                    hop_length: 2,
                    center,
                    onesided,
                    norm: FftNorm::Ortho,
                };
                let y = x.stft(opts, Some(&w))?;
                let seed = sample(y.dims(), DType::F64)?;
                y.backward_with(&seed)?;
                let expected = inner(&y.detach(), &seed)?;
                close(
                    expected,
                    inner(&x.detach(), &x.grad()?.unwrap())?,
                    DType::F64,
                );
                close(
                    expected,
                    inner(&w.detach(), &w.grad()?.unwrap())?,
                    DType::F64,
                );
                x.zero_grad()?;
                w.zero_grad()?;
                assert!(!no_grad(|| x.stft(opts, Some(&w)))?.requires_grad());
            }
        }
    }
    Ok(())
}

#[test]
fn stft_overlap_and_empty_frames() -> Result<()> {
    let x = Tensor::ones(5, DType::F32, &CPU)?;
    let mut opts = StftOptions::new(3);
    opts.center = false;
    let dx = grad(|t| t.stft(opts, None)?.get(0)?.get_on_dim(1, 0)?.sum_all())(&x)?;
    assert_eq!(dx.to_vec::<f32>()?, [1., 2., 3., 2., 1.]);
    for (shape, center) in [(vec![2, 1], false), (vec![0, 8], true), (vec![2, 0], true)] {
        let x = Tensor::ones(shape, DType::F32, &CPU)?.require_grad()?;
        let w = Tensor::ones(3, DType::F32, &CPU)?.require_grad()?;
        let opts = StftOptions {
            center,
            ..StftOptions::new(4)
        };
        x.stft(opts, Some(&w))?.sum_all()?.backward()?;
        assert_eq!(
            x.grad()?.unwrap().to_vec::<f32>()?,
            vec![0.; x.elem_count()]
        );
        assert_eq!(w.grad()?.unwrap().to_vec::<f32>()?, [0.; 3]);
    }
    let empty = Tensor::ones([3, 0], DType::F32, &CPU)?;
    let dx = grad(|t| t.rfft(-1, Some(4), FftNorm::Forward)?.sum_all())(&empty)?;
    assert_eq!(dx.dims(), empty.dims());
    Ok(())
}

#[test]
fn snapshots_keep_only_opposite_operands() -> Result<()> {
    let x = sample(&[6], DType::F32)?.require_grad()?;
    let w = sample(&[3], DType::F32)?;
    let y = x.stft(StftOptions::new(4), Some(&w))?;
    assert!(x.is_storage_unique());
    assert!(!w.is_storage_unique());
    drop(y);
    assert!(w.is_storage_unique());
    let (_, pb) = vjp(|t| t.fft(-1, None, FftNorm::Ortho), &x)?;
    let saved = x.weak_storage();
    drop(x);
    assert!(saved.upgrade().is_none());
    assert_eq!(pb.apply(&sample(&[6, 2], DType::F32)?)?.dims(), [6]);
    Ok(())
}

fn assert_close(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims());
    assert_eq!(actual.dtype(), expected.dtype());
    assert!(!actual.requires_grad());
    let values = |t: &Tensor| t.to_dtype(DType::F64)?.to_vec::<f64>();
    for (a, e) in values(actual)?.into_iter().zip(values(expected)?) {
        close(a, e, actual.dtype());
    }
    Ok(())
}

// With x fixed, the only outer dependence is the cotangent g. The VJP of
// g -> A* g at direction u must be A u, including padding and truncation.
fn check_double_adjoint(x: &Tensor, transform: impl Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
    let direction = x.affine(-0.7, 0.1)?;
    let expected = transform(&direction)?;
    let seed = sample(expected.dims(), x.dtype())?;
    let actual = grad(|g| {
        let (_, pb) = vjp(&transform, x)?;
        pb.apply(g)?.mul(&direction)?.sum_all()
    })(&seed)?;
    assert_close(&actual, &expected)
}

#[test]
fn fft_double_adjoint_preserves_real_pair_axes_and_length() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let real = sample(&[3, 4], dtype)?;
        let pairs = sample(&[3, 4, 2], dtype)?;
        for n in [1, 2, 3, 4, 5, 6, 9] {
            for norm in NORMS {
                for (input, op) in [
                    (
                        &real,
                        Tensor::fft as fn(&Tensor, isize, Option<usize>, FftNorm) -> Result<Tensor>,
                    ),
                    (&real, Tensor::rfft),
                    (&pairs, Tensor::fft_complex),
                    (&pairs, Tensor::ifft),
                    (&pairs, Tensor::irfft),
                ] {
                    for axis in [0, -1] {
                        check_double_adjoint(input, |x| op(x, axis, Some(n), norm))?;
                    }
                }
            }
        }
        check_double_adjoint(&sample(&[3, 0], dtype)?, |t| {
            t.rfft(-1, Some(4), FftNorm::Ortho)
        })?;
    }
    Ok(())
}

#[test]
fn stft_double_adjoint_and_empty_frame_gradients() -> Result<()> {
    let window = sample(&[3], DType::F64)?;
    for (shape, center) in [
        ([2, 8], true),
        ([2, 1], false),
        ([0, 8], true),
        ([2, 0], true),
    ] {
        let signal = sample(&shape, DType::F64)?;
        let options = StftOptions {
            center,
            ..StftOptions::new(4)
        };
        check_double_adjoint(&signal, |x| x.stft(options, None))?;
        check_double_adjoint(&signal, |x| x.stft(options, Some(&window)))?;
        check_double_adjoint(&window, |w| signal.stft(options, Some(w)))?;
    }
    Ok(())
}

#[test]
fn stft_mixed_partials_swap_operands_and_release_saved_values() -> Result<()> {
    let signal = sample(&[2, 7], DType::F64)?;
    let window = sample(&[3], DType::F64)?;
    let opts = StftOptions::new(5);
    let seed = sample(signal.stft(opts, Some(&window))?.dims(), DType::F64)?;
    let loss = |x: &Tensor, w: &Tensor| x.stft(opts, Some(w))?.mul(&seed)?.sum_all();
    let mixed_x = grad(|x| grad(|w| loss(x, w))(&window)?.mul(&window)?.sum_all());
    let mixed_w = grad(|w| grad(|x| loss(x, w))(&signal)?.mul(&signal)?.sum_all());
    assert_close(&mixed_x(&signal)?, &grad(|x| loss(x, &window))(&signal)?)?;
    assert_close(&mixed_w(&window)?, &grad(|w| loss(&signal, w))(&window)?)?;
    assert!(signal.is_storage_unique() && window.is_storage_unique() && seed.is_storage_unique());
    Ok(())
}
