use rivet_core::{DType, Device, Error, PadMode, Result, Tensor};

const CPU: Device = Device::Cpu;

#[test]
fn circular_padding_wraps_arbitrary_widths_and_checks_empty_axes() -> Result<()> {
    let x = Tensor::arange(0i64, 6, &CPU)?.reshape([3, 2])?.t()?;
    let padded = x.pad(&[(5, 2), (7, 4)], PadMode::Circular)?;
    assert_eq!(padded.dims(), [9, 14]);
    let values = padded.to_vec::<i64>()?;
    for i in 0..9 {
        for j in 0..14 {
            assert_eq!(values[i * 14 + j], (2 * ((j + 2) % 3) + (i + 1) % 2) as i64);
        }
    }
    let empty = Tensor::zeros([0, 2], DType::F32, &CPU)?;
    assert_eq!(empty.pad(&[(1, 3)], PadMode::Circular)?.dims(), [0, 6]);
    assert!(matches!(
        empty.pad(&[(1, 1), (0, 0)], PadMode::Circular),
        Err(Error::InvalidPadding {
            mode: "circular",
            dim: 0,
            ..
        })
    ));
    assert_eq!(x.id(), x.pad(&[(0, 0)], PadMode::Circular)?.id());
    assert!(matches!(
        x.pad(&[(usize::MAX, 1)], PadMode::Circular),
        Err(Error::ShapeElementCountOverflow)
    ));
    Ok(())
}

#[cfg(feature = "autograd")]
mod tracked {
    use super::*;
    use rivet_core::{
        PaddingSide,
        autograd::{grad, no_grad, vjp},
    };

    #[test]
    fn constant_padding_ignores_nonfinite_borders_and_crops_empty_axes() -> Result<()> {
        let x = Tensor::ones([2, 3], DType::F64, &CPU)?.require_grad()?;
        let pad = [(1, 2), (2, 1)];
        let y = x.pad_constant(&pad, -5f64)?;
        let seed = Tensor::arange(1f64, 7., &CPU)?.reshape([2, 3])?;
        y.backward_with(&seed.pad_constant(&pad, f64::NAN)?)?;
        assert_eq!(x.grad()?.unwrap().to_vec::<f64>()?, seed.to_vec::<f64>()?);
        assert!(!no_grad(|| x.pad_with_zeros(0, 0, 0))?.requires_grad());
        let empty = Tensor::zeros([2, 0], DType::F64, &CPU)?;
        assert_eq!(
            grad(|t| t.pad_with_zeros(1, 3, 2)?.sum_all())(&empty)?.dims(),
            [2, 0]
        );
        assert_eq!(
            grad(|t| t.pad(&[(1, 1), (0, 0)], PadMode::Reflect)?.sum_all())(&empty)?.dims(),
            [2, 0]
        );
        Ok(())
    }

    #[test]
    fn boundary_adjoint_accumulates_corners_and_replays_forward() -> Result<()> {
        let x = Tensor::arange(0f64, 24., &CPU)?
            .reshape([4, 3, 2])?
            .transpose(0, 1)?;
        let direction = x.affine(0.25, -2.)?;
        let widths = [(2, 1), (1, 2), (0, 0)];
        for mode in [
            PadMode::Zero,
            PadMode::Edge,
            PadMode::Reflect,
            PadMode::Circular,
        ] {
            let f = |t: &Tensor| t.pad(&widths, mode);
            let (value, pb) = vjp(f, &x)?;
            let seed = Tensor::arange(0f64, 84., &CPU)?
                .reshape([2, 7, 6])?
                .transpose(0, 2)?;
            let inner = |a: &Tensor, b: &Tensor| a.mul(b)?.sum_all()?.to_scalar::<f64>();
            assert_eq!(inner(&value, &seed)?, inner(&x, &pb.apply(&seed)?)?);
            let replay = grad(|g| vjp(f, &x)?.1.apply(g)?.mul(&direction)?.sum_all())(&seed)?;
            assert_eq!(replay.to_vec::<f64>()?, f(&direction)?.to_vec::<f64>()?);
            let df = grad(|t| f(t)?.square()?.sum_all());
            let hx = grad(|t| df(t)?.mul(&direction)?.sum_all())(&x)?;
            assert_eq!(hx.to_vec::<f64>()?, df(&direction)?.to_vec::<f64>()?);
        }
        let line = Tensor::ones(3, DType::F32, &CPU)?;
        let dx = grad(|t| t.pad_with_same(0, 3, 2)?.sum_all())(&line)?;
        assert_eq!(dx.to_vec::<f32>()?, [4., 1., 3.]);
        Ok(())
    }

    #[test]
    fn variable_batches_crop_each_position_and_merge_aliases() -> Result<()> {
        let x = Tensor::arange(1f64, 5., &CPU)?
            .reshape([2, 2])?
            .require_grad()?;
        let short = x.narrow(0, 0, 1)?;
        let empty = x.narrow(0, 0, 0)?;
        let seed = Tensor::arange(1f64, 17., &CPU)?.reshape([4, 2, 2])?;
        for side in [PaddingSide::Left, PaddingSide::Right] {
            let (batch, lengths) = Tensor::pad_sequence(&[&x, &short, &x, &empty], f64::NAN, side)?;
            assert_eq!(lengths.to_vec::<i64>()?, [2, 1, 2, 0]);
            assert!(
                !lengths.requires_grad() && !lengths.lengths_to_mask(None, side)?.requires_grad()
            );
            batch.backward_with(&seed)?;
            let extra = if side == PaddingSide::Left { 7. } else { 5. };
            assert_eq!(
                x.grad()?.unwrap().to_vec::<f64>()?,
                [10. + extra, 13. + extra, 14., 16.]
            );
            x.zero_grad()?;
        }
        let stack =
            |t: &Tensor| Tensor::stack_padded(&[t, &t.t()?, &t.narrow(1, 0, 1)?], &[4, 3], -1f64);
        let df = grad(|t| stack(t)?.square()?.sum_all());
        let hv = grad(|t| df(t)?.sum_all())(&x)?;
        assert_eq!(hv.to_vec::<f64>()?, [6., 4., 6., 4.]);
        assert!(x.grad()?.is_none());
        Ok(())
    }

    #[test]
    fn boundary_pullback_is_concurrent_and_releases_the_source() -> Result<()> {
        let x = Tensor::ones(2, DType::F64, &CPU)?;
        let data = x.weak_storage();
        let (_, pb) = vjp(|t| t.pad(&[(5, 3)], PadMode::Circular), &x)?;
        drop(x);
        assert!(data.upgrade().is_none());
        assert!(pb.apply_scalar().is_err());
        std::thread::scope(|scope| {
            for scale in [1f64, -1., 2.] {
                let pb = &pb;
                scope.spawn(move || {
                    let seed = Tensor::full(scale, 10, &CPU).unwrap();
                    assert_eq!(
                        pb.apply(&seed).unwrap().to_vec::<f64>().unwrap(),
                        [5. * scale; 2]
                    );
                });
            }
        });
        Ok(())
    }
}
