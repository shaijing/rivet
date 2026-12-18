use rivet_core::{DType, Device, Generator, GridIndexing, PaddingSide, Result, Tensor};

const CPU: Device = Device::Cpu;

#[test]
fn construction_keeps_integer_precision_and_endpoints() -> Result<()> {
    let n = (1i64 << 53) + 1;
    let x = Tensor::linspace(n, n + 6, 4, true, &CPU)?;
    assert_eq!(x.to_vec::<i64>()?, [n, n + 2, n + 4, n + 6]);
    assert_eq!(x.full_like(n)?.to_vec::<i64>()?, [n; 4]);
    assert!(x.full_like(0u8).is_err());
    assert_eq!(
        Tensor::linspace(i64::MIN, i64::MAX, 3, true, &CPU)?.to_vec::<i64>()?,
        [i64::MIN, 0, i64::MAX]
    );
    assert_eq!(
        Tensor::linspace(1f32, 4., 3, false, &CPU)?.to_vec::<f32>()?,
        [1., 2., 3.]
    );
    assert_eq!(Tensor::linspace(2u8, 1, 0, true, &CPU)?.dims(), [0]);
    assert_eq!(
        Tensor::linspace(3., 7., 1, true, &CPU)?.to_vec::<f64>()?,
        [3.]
    );
    assert_eq!(
        Tensor::logspace(0., 2., 3, 2., true, DType::F32, &CPU)?.to_vec::<f32>()?,
        [1., 2., 4.]
    );
    assert!(Tensor::logspace(0., 2., 3, -1., true, DType::F64, &CPU).is_err());
    assert_eq!(
        Tensor::eye(3, 2, -1, DType::I16, &CPU)?.to_vec::<i16>()?,
        [0, 0, 1, 0, 0, 1]
    );
    assert_eq!(
        Tensor::eye(usize::MAX, 0, isize::MIN, DType::U8, &CPU)?.elem_count(),
        0
    );
    assert!(Tensor::eye(usize::MAX, 2, 0, DType::U8, &CPU).is_err());
    Ok(())
}

#[test]
fn grids_share_strided_vectors_and_cartesian_grid_materializes() -> Result<()> {
    let a = Tensor::arange(0i32, 6, &CPU)?
        .reshape((2, 3))?
        .get_on_dim(1, 1)?;
    let b = Tensor::arange(5i32, 8, &CPU)?;
    let xy = Tensor::meshgrid(&[&a, &b], GridIndexing::XY)?;
    assert_eq!(xy[0].dims(), [3, 2]);
    assert_eq!(xy[0].stride()?, [0, 3]);
    assert!(xy[0].same_storage(&a) && xy[1].same_storage(&b));
    assert_eq!(xy[0].to_vec::<i32>()?, [1, 4, 1, 4, 1, 4]);
    let ij = Tensor::cartesian_grid(&[&a, &b], GridIndexing::IJ)?;
    assert_eq!(ij.dims(), [2, 3, 2]);
    assert_eq!(ij.to_vec::<i32>()?, [1, 5, 1, 6, 1, 7, 4, 5, 4, 6, 4, 7]);
    assert!(!ij.same_storage(&a));
    assert!(Tensor::meshgrid(&[], GridIndexing::IJ).is_err());
    assert!(Tensor::meshgrid(&[&ij], GridIndexing::XY).is_err());
    let empty = b.narrow(0, 3, 0)?;
    assert_eq!(
        Tensor::cartesian_grid(&[&empty, &a], GridIndexing::IJ)?.dims(),
        [0, 2, 2]
    );
    Ok(())
}

#[test]
fn sequence_masks_use_lengths_and_ignore_masked_nan() -> Result<()> {
    let x = Tensor::arange(0f32, 6., &CPU)?.reshape((2, 3))?.t()?;
    let short = x.narrow(0, 0, 1)?;
    let empty = x.narrow(0, 3, 0)?;
    for side in [PaddingSide::Left, PaddingSide::Right] {
        let (batch, lengths) = Tensor::pad_sequence(&[&x, &short, &empty], f32::NAN, side)?;
        assert_eq!(lengths.to_vec::<i64>()?, [3, 1, 0]);
        let valid = lengths.lengths_to_mask(None, side)?.unsqueeze(2)?;
        assert_eq!(batch.dims(), [3, 3, 2]);
        assert!(batch.is_contiguous());
        assert_eq!(
            batch
                .masked_sum(&valid, Some(&[1]), false)?
                .to_vec::<f32>()?,
            [3., 12., 0., 3., 0., 0.]
        );
        assert_eq!(
            batch
                .masked_mean(&valid, Some(&[-2]), true)?
                .to_vec::<f32>()?,
            [1., 4., 0., 3., 0., 0.]
        );
        assert_eq!(
            batch.masked_mean(&valid, None, false)?.to_scalar::<f32>()?,
            2.25
        );
        assert!(lengths.lengths_to_mask(Some(2), side).is_err());
    }
    assert!(Tensor::pad_sequence(&[&x, &x.t()?], 0f32, PaddingSide::Left).is_err());
    assert!(
        Tensor::full(-1i64, [2], &CPU)?
            .lengths_to_mask(None, PaddingSide::Right)
            .is_err()
    );
    let large = (1i64 << 53) + 1;
    let x = Tensor::from_slice(&[large, large + 2], 2, &CPU)?;
    assert_eq!(
        x.masked_mean(&Tensor::full(1u8, (), &CPU)?, None, false)?
            .to_scalar::<i64>()?,
        large + 1
    );
    Ok(())
}

#[test]
fn counts_support_sparse_labels_weights_and_nonfinite_values() -> Result<()> {
    let x = Tensor::from_slice(&[i64::MAX, -1, 4, -1, i64::MAX], 5, &CPU)?;
    assert!(x.bincount(0, None, 1000).is_err());
    assert!(x.get(0)?.unsqueeze(0)?.bincount(0, None, 1000).is_err());
    let (labels, freq) = x.unique_with_counts()?;
    assert_eq!(labels.to_vec::<i64>()?, [-1, 4, i64::MAX]);
    assert_eq!(freq.to_vec::<i64>()?, [2, 1, 2]);
    let categories = Tensor::from_slice(&[2u8, 0, 2], 3, &CPU)?;
    let w = Tensor::from_slice(&[0.125f64, 1., 0.25], 3, &CPU)?;
    assert_eq!(
        categories.bincount(4, Some(&w), 4)?.to_vec::<f64>()?,
        [1., 0., 0.375, 0.]
    );
    let data = Tensor::from_slice(&[0., 1., 2., f64::NAN, f64::INFINITY], 5, &CPU)?;
    let (hist, edges) = data.histogram(2, None, None)?;
    assert_eq!(edges.to_vec::<f64>()?, [0., 1., 2.]);
    assert_eq!(hist.to_vec::<i64>()?, [1, 2]);
    assert!(data.histogram(0, None, None).is_err());
    assert!(data.histogram(2, Some((1., 1.)), None).is_err());
    Ok(())
}

#[test]
fn streams_replay_and_partition_by_logical_id() -> Result<()> {
    let mut g = Generator::new(4);
    assert_eq!(
        Tensor::randperm(8, &CPU, &mut g)?.to_vec::<i64>()?,
        [6, 0, 5, 1, 7, 3, 4, 2]
    );
    let state = g.state();
    let x = Tensor::randn((8, 4), DType::F32, &CPU, &mut g)?;
    g.set_state(state);
    assert_eq!(x.to_vec::<f32>()?, x.randn_like(&mut g)?.to_vec::<f32>()?);
    let sample =
        |id| Tensor::randint(-3, 8, 32, DType::I16, &CPU, &mut g.fork(id))?.to_vec::<i16>();
    assert_eq!(sample(9)?, sample(9)?);
    assert_ne!(sample(9)?, sample(10)?);
    let ordered = (0..24).map(sample).collect::<Result<Vec<_>>>()?;
    use rayon::prelude::*;
    for workers in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            (0..24)
                .into_par_iter()
                .map(sample)
                .collect::<Result<Vec<_>>>()
        })?;
        assert_eq!(actual, ordered);
    }
    Ok(())
}

#[test]
fn probability_sampling_validates_each_row_before_committing_state() -> Result<()> {
    let mut g = Generator::new(91);
    let weights = Tensor::from_slice(&[0., 1., 0., 0., 0., 2.], (2, 3), &CPU)?;
    assert_eq!(weights.categorical(&mut g)?.to_vec::<i64>()?, [1, 2]);
    assert_eq!(
        weights.multinomial(3, true, &mut g)?.to_vec::<i64>()?,
        [1, 1, 1, 2, 2, 2]
    );
    let state = g.state();
    assert!(weights.multinomial(2, false, &mut g).is_err());
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        let x = Tensor::from_slice(&[1., 1., 0., bad], (2, 2), &CPU)?;
        assert!(x.categorical(&mut g).is_err());
        assert_eq!(g.state(), state);
    }
    let tiny = Tensor::from_slice(&[f64::MIN_POSITIVE, 0., f64::MAX], 3, &CPU)?;
    assert_eq!(tiny.multinomial(2, false, &mut g)?.to_vec::<i64>()?, [2, 0]);
    Ok(())
}
