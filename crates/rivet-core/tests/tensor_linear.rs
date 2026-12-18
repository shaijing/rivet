use rivet_core::{DType, Device, Error, Result, Tensor};

const CPU: Device = Device::Cpu;

#[test]
fn diagonal_preserves_storage_axis_order_and_offsets() -> Result<()> {
    let x = Tensor::arange(0i32, 24, &CPU)?.reshape([2, 3, 4])?;
    let view = x.diagonal(1, 0, 2)?;
    assert!(view.same_storage(&x));
    assert_eq!(view.stride()?, &[4, 13]);
    assert_eq!(view.dims(), [3, 2]);
    assert_eq!(view.to_vec::<i32>()?, [1, 14, 5, 18, 9, 22]);
    assert_eq!(view.layout()?, x.diagonal(-1, 2, 0)?.layout()?);
    assert_eq!(x.trace(1, 0, 2)?.to_vec::<i32>()?, [15, 23, 31]);
    assert!(x.diagonal(0, 1, 1).is_err());
    assert!(x.diag(0).is_err());
    let y = Tensor::from_slice(&[1i32, 2], 2, &CPU)?;
    assert_eq!(y.diag(-1)?.to_vec::<i32>()?, [0, 0, 0, 1, 0, 0, 0, 2, 0]);
    assert_eq!(y.diag(1)?.diag(1)?.to_vec::<i32>()?, [1, 2]);
    for k in [isize::MIN, isize::MAX] {
        assert!(matches!(y.diag(k), Err(Error::ShapeElementCountOverflow)));
        assert_eq!(x.diagonal(k, 1, 2)?.dims(), [2, 0]);
        assert_eq!(x.trace(k, 1, 2)?.to_vec::<i32>()?, [0, 0]);
    }
    Ok(())
}

#[test]
fn triangular_selection_and_exclusion_masks() -> Result<()> {
    let x = Tensor::arange(1i32, 7, &CPU)?.reshape([3, 2])?.t()?;
    assert_eq!(x.tril(1)?.to_vec::<i32>()?, [1, 3, 0, 2, 4, 6]);
    assert_eq!(x.triu(1)?.to_vec::<i32>()?, [0, 3, 5, 0, 0, 6]);
    assert_eq!(
        Tensor::triu_mask([2, 3], 1, &CPU)?.to_vec::<u8>()?,
        [1, 0, 0, 1, 1, 0]
    );
    assert_eq!(
        Tensor::tril_mask([2, 3], 1, &CPU)?.to_vec::<u8>()?,
        [0, 0, 1, 0, 0, 0]
    );
    assert_eq!(x.tril(isize::MIN)?.to_vec::<i32>()?, [0; 6]);
    assert_eq!(x.triu(isize::MIN)?.to_vec::<i32>()?, x.to_vec::<i32>()?);
    assert_eq!(x.triu(isize::MAX)?.to_vec::<i32>()?, [0; 6]);
    assert_eq!(Tensor::triu_mask([2, 0, 3], 0, &CPU)?.elem_count(), 0);
    assert!(Tensor::tril_mask([3], 0, &CPU).is_err());
    Ok(())
}

#[test]
fn vector_norm_and_similarity_cover_strides_zeros_and_extremes() -> Result<()> {
    let x = Tensor::from_slice(&[3f64, -4., 0., 0.], [2, 2], &CPU)?.t()?;
    assert_eq!(x.vector_norm(0, 2., true)?.dims(), [1, 2]);
    assert_eq!(x.vector_norm(0, 2., false)?.to_vec::<f64>()?, [5., 0.]);
    assert_eq!(x.vector_norm(0, 0., false)?.to_vec::<f64>()?, [2., 0.]);
    assert_eq!(
        x.vector_norm(0, f64::INFINITY, false)?.to_vec::<f64>()?,
        [4., 0.]
    );
    assert_eq!(
        x.normalize(0, 2., 10.)?.to_vec::<f64>()?,
        [0.3, 0., -0.4, 0.]
    );
    let axis = Tensor::from_slice(&[1f64, 0.], [2, 1], &CPU)?;
    assert_eq!(
        x.cosine_similarity(&axis, 0, 0.)?.to_vec::<f64>()?,
        [0.6, 0.]
    );
    let huge = Tensor::from_slice(&[f64::MAX], 1, &CPU)?.broadcast_as([4])?;
    assert_eq!(huge.normalize(0, 2., 0.)?.to_vec::<f64>()?, [0.5; 4]);
    assert_eq!(huge.cosine_similarity(&huge, 0, 0.)?.to_vec::<f64>()?, [1.]);
    let empty = Tensor::zeros([2, 0], DType::F32, &CPU)?;
    assert_eq!(empty.vector_norm(1, 2., false)?.to_vec::<f32>()?, [0.; 2]);
    assert_eq!(
        empty.cosine_similarity(&empty, 1, 1e-8)?.to_vec::<f32>()?,
        [0.; 2]
    );
    assert!(x.vector_norm(0, -1., false).is_err());
    assert!(x.normalize(0, 0., 1.).is_err());
    assert!(x.normalize(0, 2., -1.).is_err());
    assert!(x.cosine_similarity(&x, 1, f64::NAN).is_err());
    Ok(())
}

#[test]
fn cross_broadcasts_and_obeys_wrapping_integer_arithmetic() -> Result<()> {
    let a = Tensor::from_slice(&[1u8, 0, 0, 0, 1, 0], [2, 3], &CPU)?.t()?;
    let b = Tensor::from_slice(&[0u8, 0, 1], [3, 1], &CPU)?;
    assert_eq!(a.cross(&b, 0)?.to_vec::<u8>()?, [0, 1, 255, 0, 0, 0]);
    assert!(a.cross(&b, 1).is_err());
    Ok(())
}

#[test]
fn covariance_uses_observations_and_correction() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 2., 4., 3., 6.], [3, 2], &CPU)?;
    assert_eq!(x.cov(0, 1)?.to_vec::<f64>()?, [1., 2., 2., 4.]);
    assert_eq!(x.t()?.cov(1, 1)?.to_vec::<f64>()?, [1., 2., 2., 4.]);
    assert_eq!(
        x.broadcast_as([2, 3, 2])?.cov(1, 1)?.to_vec::<f64>()?,
        [1., 2., 2., 4., 1., 2., 2., 4.]
    );
    assert_eq!(x.get_on_dim(1, 0)?.cov(0, 0)?.to_vec::<f64>()?, [2. / 3.]);
    assert!(x.cov(0, 3).is_err());
    assert!(x.cov(0, usize::MAX).is_err());
    Ok(())
}
