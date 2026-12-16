use rivet_core::{DType, Device, Error, OpId, OpParams, OpResult, Result, Tensor};

#[test]
fn lapack_solves_strided_inputs_and_preserves_storage() -> Result<()> {
    let a = Tensor::from_slice(&[0., 2., 1., 3.], (2, 2), &Device::Cpu)?.t()?;
    let b = Tensor::from_slice(&[2., 8.], 2, &Device::Cpu)?;
    let x = a.solve(&b)?;
    assert_eq!(x.to_vec::<f64>()?, [1., 2.]);
    assert_eq!(a.det()?.to_vec0::<f64>()?, -2.);
    assert_eq!(a.inv()?.to_vec::<f64>()?, [-1.5, 0.5, 1., 0.]);
    assert_eq!(a.to_vec::<f64>()?, [0., 1., 2., 3.]);
    assert_eq!(b.to_vec::<f64>()?, [2., 8.]);
    assert!(!x.same_storage(&b));
    Ok(())
}

#[test]
fn lapack_reports_invalid_inputs_and_singularities() -> Result<()> {
    let a = Tensor::ones((2, 2), DType::F32, &Device::Cpu)?;
    assert_eq!(a.det()?.to_vec0::<f32>()?, 0.);
    assert!(matches!(a.inv(), Err(Error::SingularPivot { index: 1 })));
    assert!(matches!(
        a.solve(&a),
        Err(Error::SingularPivot { index: 1 })
    ));
    assert!(matches!(
        a.cholesky(),
        Err(Error::NotPositiveDefinite { minor: 2 })
    ));
    assert!(
        a.solve(&Tensor::ones(3, DType::F32, &Device::Cpu)?)
            .is_err()
    );
    assert!(a.solve(&a.to_dtype(DType::F64)?).is_err());
    assert!(a.to_dtype(DType::I32)?.qr().is_err());
    assert!(a.flatten_all()?.svd().is_err());
    assert!(Tensor::apply(OpId::Inv, &[&a], &OpParams::Dim(0)).is_err());
    Ok(())
}

#[test]
fn lapack_shapes_and_empty_matrices() -> Result<()> {
    for (m, n) in [(0, 0), (0, 3), (2, 0), (3, 2), (2, 3)] {
        let a = Tensor::ones((m, n), DType::F64, &Device::Cpu)?;
        let k = m.min(n);
        let (q, r) = a.qr()?;
        assert_eq!(q.dims(), [m, k]);
        assert_eq!(r.dims(), [k, n]);
        let OpResult::Triple(u, s, vt) = Tensor::apply(OpId::Svd, &[&a], &OpParams::None)? else {
            panic!("expected SVD factors")
        };
        assert_eq!(u.dims(), [m, k]);
        assert_eq!(s.dims(), [k]);
        assert_eq!(vt.dims(), [k, n]);
        if m != n {
            assert!(a.inv().is_err());
        }
    }
    let a = Tensor::zeros((0, 0), DType::F64, &Device::Cpu)?;
    assert_eq!(a.det()?.to_vec0::<f64>()?, 1.);
    assert_eq!(a.eigh()?.0.dims(), [0]);
    assert_eq!(a.cholesky()?.dims(), [0, 0]);
    assert_eq!(a.solve(&a)?.dims(), [0, 0]);
    Ok(())
}
