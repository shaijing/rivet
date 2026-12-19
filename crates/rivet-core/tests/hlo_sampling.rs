use rivet_core::{DType, Device, Generator, PaddingSide, Result, Tensor};

const CPU: Device = Device::Cpu;

#[test]
fn integer_stream_preserves_rejection_and_shuffle_order() -> Result<()> {
    for seed in [0, 42, u64::MAX] {
        let mut g = Generator::new(seed);
        let mut state = Tensor::rng_state(seed, &CPU)?;
        for (lo, hi) in [
            (i64::MIN as i128, 5),
            (-9, 11),
            (0, 32),
            (i64::MIN as i128, 1i128 << 63),
        ] {
            let (draw, next) = state.rng_randint(lo, hi, (3, 4), DType::I64)?;
            let expected = (0..12)
                .map(|_| {
                    let width = (hi - lo) as u64;
                    let x = if width == 0 {
                        g.next_u64()
                    } else {
                        g.gen_range_usize(0..width as usize).unwrap() as u64
                    };
                    (lo + i128::from(x)) as i64
                })
                .collect::<Vec<_>>();
            assert_eq!(draw.to_vec::<i64>()?, expected);
            assert_eq!(next.to_vec0::<i64>()? as u64, g.state());
            state = next;
        }
        for n in [0, 1, 17, 257] {
            let (draw, next) = state.rng_randperm(n)?;
            let mut expected = (0..n as i64).collect::<Vec<_>>();
            g.shuffle(&mut expected);
            assert_eq!(draw.to_vec::<i64>()?, expected);
            assert_eq!(next.to_vec0::<i64>()? as u64, g.state());
            state = next;
        }
    }
    Ok(())
}

#[test]
fn weighted_stream_ignores_zero_weights_and_preserves_state() -> Result<()> {
    let w = Tensor::from_slice(&[0., 1., 0., 2., 1., 0., 2., 3.], (2, 4), &CPU)?;
    let mut state = Tensor::rng_state(7, &CPU)?;
    let mut g = Generator::new(7);
    for (samples, replacement) in [(2, false), (0, true), (11, true)] {
        let (draw, next) = state.rng_multinomial(&w, samples, replacement)?;
        let expected = w.multinomial(samples, replacement, &mut g)?;
        assert_eq!(draw.to_vec::<i64>()?, expected.to_vec::<i64>()?);
        assert_eq!(next.to_vec0::<i64>()? as u64, g.state());
        state = next;
    }
    assert!(state.rng_multinomial(&w, 3, false).is_err());
    assert!(state.rng_multinomial(&w.neg()?, 1, true).is_err());
    Ok(())
}

#[test]
fn padded_joins_preserve_side_and_fill() -> Result<()> {
    let a = Tensor::from_slice(&[1i32, 2], (2, 1), &CPU)?;
    let b = Tensor::from_slice(&[3i32], (1, 1), &CPU)?;
    let (y, n) = Tensor::pad_sequence(&[&a, &b], -1i32, PaddingSide::Left)?;
    assert_eq!(y.to_vec::<i32>()?, [1, 2, -1, 3]);
    assert_eq!(n.to_vec::<i64>()?, [2, 1]);
    let y = Tensor::stack_padded(&[&a, &b], &[2, 2], -1i32)?;
    assert_eq!(y.to_vec::<i32>()?, [1, -1, 2, -1, 3, -1, -1, -1]);
    Ok(())
}

#[test]
fn float_stream_consumes_exact_words() -> Result<()> {
    for seed in [0, u64::MAX] {
        let state = Tensor::rng_state(seed, &CPU)?;
        let mut g = Generator::new(seed);
        let (u, state) = state.rng_rand((2, 3), DType::F32)?;
        let expected = (0..6).map(|_| g.next_f32()).collect::<Vec<_>>();
        assert_eq!(u.to_vec::<f32>()?, expected);
        let (x, state) = state.rng_randn(3, DType::F64)?;
        let normal = Tensor::randn(3, DType::F64, &CPU, &mut g)?;
        let actual = x.to_vec::<f64>()?;
        let expected = normal.to_vec::<f64>()?;
        for (a, b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-14, "{a} vs {b}");
        }
        assert_eq!(state.to_vec0::<i64>()? as u64, g.state());
    }
    Ok(())
}

#[test]
fn quantization_handles_subnormal_scales() -> Result<()> {
    let tiny = f64::from_bits(1);
    let a = Tensor::from_slice(&[-tiny, tiny, 0., 255.], (2, 2), &CPU)?;
    let (q, s, z) = a.quantize_dynamic(Some(0))?;
    assert_eq!(s.to_vec::<f64>()?, [tiny, 1.]);
    assert_eq!(z.to_vec::<u8>()?, [1, 0]);
    assert_eq!(q.to_vec::<u8>()?, [0, 2, 0, 255]);
    assert_eq!(a.quantize(&s, &z, Some(0))?.to_vec::<u8>()?, [0, 2, 0, 255]);
    assert_eq!(
        q.dequantize(&s, &z, Some(0), DType::F64)?.to_vec::<f64>()?,
        a.to_vec::<f64>()?
    );
    Ok(())
}

#[cfg(feature = "cuda-13")]
#[test]
fn cuda_short_integer_draws_preserve_rejections_and_next_states() -> Result<()> {
    if rivet_core::cuda_device_count()? == 0 {
        return Ok(());
    }
    // SplitMix64 maps zero to zero. Place that rejected word at the
    // first or second draw and include lanes requiring no retries.
    let step = 0x9e37_79b9_7f4a_7c15u64;
    let seeds = [
        step.wrapping_neg() as i64,
        0,
        step.wrapping_mul(2).wrapping_neg() as i64,
        -1,
    ];
    let states = Tensor::from_slice(&seeds, (2, 2), &Device::Cuda(0))?;
    for (width, n) in [(9, 1), (9, 2), (3, 2), (9, 3), (20, 2)] {
        let (draw, next) = states.rng_randint(-4, width as i128 - 4, n, DType::I64)?;
        let mut expected = Vec::new();
        let mut positions = Vec::new();
        for seed in seeds {
            let mut generator = Generator::new(seed as u64);
            for _ in 0..n {
                expected.push(generator.gen_range_usize(0..width)? as i64 - 4);
            }
            positions.push(generator.state() as i64);
        }
        assert_eq!(draw.dims(), &[2, 2, n]);
        assert_eq!(draw.cpu()?.to_vec::<i64>()?, expected);
        assert_eq!(next.cpu()?.to_vec::<i64>()?, positions);
    }
    Ok(())
}
