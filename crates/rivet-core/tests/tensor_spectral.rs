use rivet_core::{DType, Device, FftNorm, Result, StftOptions, Tensor};

const CPU: Device = Device::Cpu;

#[test]
fn odd_and_even_lanes_round_trip_all_scales() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], [2, 3], &CPU)?.transpose(0, 1)?;
    for dim in [0, -1] {
        for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
            let n = x.dims()[x.normalize_axis(dim)?];
            let output = x.rfft(dim, None, norm)?.irfft(dim, Some(n), norm)?;
            assert_eq!(output.dims(), x.dims());
            for (actual, expected) in output.to_vec::<f64>()?.into_iter().zip(x.to_vec::<f64>()?) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn full_spectrum_pair_layout_and_padding() -> Result<()> {
    let norm = FftNorm::Backward;
    let x = Tensor::from_slice(&[0f32, 1.], [2], &CPU)?;
    let spectrum = x.fft(-1, Some(4), norm)?;
    assert_eq!(spectrum.dims(), [4, 2]);
    assert_eq!(
        spectrum.to_vec::<f32>()?,
        [1., 0., 0., -1., -1., 0., 0., 1.]
    );
    let pair = spectrum.ifft(-1, None, norm)?;
    assert_eq!(pair.to_vec::<f32>()?, [0., 0., 1., 0., 0., 0., 0., 0.]);
    assert_eq!(
        pair.fft_complex(-1, None, norm)?.to_vec::<f32>()?,
        spectrum.to_vec::<f32>()?
    );
    assert!(x.fft(0, Some(0), norm).is_err());
    assert!(x.irfft(-1, None, norm).is_err());
    assert!(x.to_dtype(DType::I32)?.fft(0, None, norm).is_err());
    Ok(())
}

#[test]
fn stft_window_and_short_signal() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3., 4.], [4], &CPU)?;
    let mut options = StftOptions::new(2);
    options.center = false;
    let w = Tensor::from_slice(&[1f32, 2.], [2], &CPU)?;
    let output = x.stft(options, Some(&w))?;
    assert_eq!(output.dims(), [2, 3, 2]);
    let strided = Tensor::from_slice(&[0f32, 1., 0., 2.], (2, 2), &CPU)?
        .narrow(1, 1, 1)?
        .squeeze(1)?;
    assert_eq!(
        x.stft(options, Some(&strided))?.to_vec::<f32>()?,
        output.to_vec::<f32>()?
    );
    let repeated = w.narrow(0, 0, 1)?.broadcast_as([2])?;
    let ones = Tensor::ones([2], x.dtype(), &CPU)?;
    assert_eq!(
        x.stft(options, Some(&repeated))?.to_vec::<f32>()?,
        x.stft(options, Some(&ones))?.to_vec::<f32>()?
    );
    assert_eq!(
        output.to_vec::<f32>()?,
        [5., 0., 8., 0., 11., 0., -3., 0., -4., 0., -5., 0.]
    );
    assert_eq!(w.narrow(0, 0, 1)?.stft(options, None)?.dims(), [2, 0, 2]);
    assert!(x.stft(options, Some(&x)).is_err());
    options.hop_length = 0;
    assert!(x.stft(options, None).is_err());
    Ok(())
}
