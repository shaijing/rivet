use rivet_core::{DType, Device, Error, InferOptions, OpId, OpOutput, Result, Tensor, TensorSpec};

fn spec(shape: impl Into<rivet_core::Shape>) -> rivet_core::tensor::TensorSpec {
    TensorSpec::new(shape, DType::F32, Device::Cpu)
}

#[test]
fn registry_checks_arity_before_reading_inputs() {
    for def in &rivet_core::PRIMITIVES {
        let (min, max) = def.schema.inputs.bounds();
        if min > 0 {
            assert!(
                def.infer(&[], &InferOptions::default()).is_err(),
                "{}",
                def.name
            );
        }
        if let Some(n) = max {
            assert!(
                def.infer(&vec![spec(()); n + 1], &InferOptions::default())
                    .is_err(),
                "{}",
                def.name
            );
        }
    }
}

#[test]
fn binary_and_reduction_metadata_matches_eager_execution() -> Result<()> {
    let a = Tensor::ones((2, 1, 3, 4), DType::F32, &Device::Cpu)?;
    let b = Tensor::ones((1, 5, 4, 6), DType::F32, &Device::Cpu)?;
    let result = OpId::BroadcastMatmul.infer(
        &[a.spec().clone(), b.spec().clone()],
        &InferOptions::default(),
    )?;
    assert_eq!(
        result.tensors[0].concrete(),
        Some(a.broadcast_matmul(&b)?.spec().clone())
    );
    let options = InferOptions {
        dim: Some(-1),
        ..Default::default()
    };
    let out = OpId::Cummax
        .primitive()
        .infer(std::slice::from_ref(a.spec()), &options)?;
    let (values, indices) = a.cummax(3)?;
    assert_eq!(out.output, OpOutput::Pair);
    assert_eq!(out.tensors[0].concrete(), Some(values.spec().clone()));
    assert_eq!(out.tensors[1].concrete(), Some(indices.spec().clone()));
    Ok(())
}

#[test]
fn infer_without_storage_and_preserve_dynamic_axes() -> Result<()> {
    let x = spec((usize::MAX, 1));
    let pred = OpId::Argwhere.infer(&[x], &InferOptions::default())?;
    let inferred: &TensorSpec<Vec<Option<usize>>> = &pred.tensors[0];
    assert_eq!(inferred.shape, [None, Some(2)]);
    assert_eq!(pred.tensors[0].dtype, DType::I64);
    assert!(pred.tensors[0].concrete().is_none());
    let zero = OpId::BroadcastAdd.infer(&[spec((0, 1)), spec((1, 3))], &InferOptions::default())?;
    assert_eq!(zero.tensors[0].concrete(), Some(spec((0, 3))));
    let opts = InferOptions {
        range: Some((9, -1, -2)),
        dtype: Some(DType::I64),
        ..Default::default()
    };
    let out = OpId::ArangeStep.infer(&[], &opts)?;
    assert_eq!(
        out.tensors[0].concrete(),
        Some(
            Tensor::arange_step(9i64, -1, -2, &Device::Cpu)?
                .spec()
                .clone()
        )
    );
    Ok(())
}

#[test]
fn reject_shape_dtype_and_overflow_errors() {
    let p = InferOptions::default();
    assert!(matches!(
        OpId::Add.infer(&[spec((2, 3)), spec((1, 3))], &p),
        Err(Error::ShapeMismatchBinary { .. })
    ));
    assert!(matches!(
        OpId::Matmul.infer(&[spec((2, 3)), spec((4, 5))], &p),
        Err(Error::MatmulShapeMismatch { .. })
    ));
    assert!(matches!(
        OpId::Matmul.infer(&[spec((usize::MAX, 1)), spec((1, 2))], &p),
        Err(Error::ShapeElementCountOverflow)
    ));
    assert!(matches!(
        OpId::Add.infer(&[spec(2), TensorSpec::new(2, DType::I64, Device::Cpu)], &p),
        Err(Error::DTypeMismatch { .. })
    ));
    let p = InferOptions {
        shape: Some(vec![-1, -1]),
        ..p
    };
    assert!(matches!(
        OpId::ReshapeInfer.infer(&[spec((2, 3))], &p),
        Err(Error::InvalidInferredShape { .. })
    ));
}

#[test]
fn triangular_solve_accepts_a_vector_rhs() -> Result<()> {
    let a = Tensor::ones((3, 3), DType::F32, &Device::Cpu)?;
    let b = Tensor::ones(3, DType::F32, &Device::Cpu)?;
    let args = [a.spec().clone(), b.spec().clone()];
    let output = OpId::TriangularSolve.infer(&args, &InferOptions::default())?;
    assert_eq!(
        output.tensors[0].concrete(),
        Some(a.triangular_solve(&b, false, true)?.spec().clone())
    );
    let right = InferOptions {
        right_side: true,
        ..Default::default()
    };
    assert!(
        OpId::TriangularSolveWithOptions
            .infer(&args, &right)
            .is_err()
    );
    Ok(())
}

#[test]
fn matrix_rules_distinguish_batch_reduction_and_rhs_rank() -> Result<()> {
    let options = InferOptions::default();
    let reduced = [spec((2, 5)), spec((4, 2, 3)), spec((4, 3, 5))];
    assert_eq!(
        OpId::Addbmm.infer(&reduced, &options)?.tensors[0].concrete(),
        Some(spec((2, 5)))
    );
    assert!(OpId::Baddbmm.infer(&reduced, &options).is_err());
    assert!(OpId::Addmm.infer(&reduced, &options).is_err());

    let inputs = [spec((4, 3, 3)), spec((4, 3))];
    assert_eq!(
        OpId::BatchTriangularSolveVector
            .infer(&inputs, &options)?
            .tensors[0]
            .concrete(),
        Some(spec((4, 3)))
    );
    assert!(OpId::BatchTriangularSolve.infer(&inputs, &options).is_err());
    Ok(())
}

#[test]
fn matrix_rules_apply_transpose_to_the_correct_dimensions() -> Result<()> {
    let options = InferOptions {
        transpose: true,
        ..Default::default()
    };
    let matrix = [spec((2, 3))];
    assert_eq!(
        OpId::Gram.infer(&matrix, &options)?.tensors[0].concrete(),
        Some(spec((3, 3)))
    );
    assert_eq!(
        OpId::MatrixCopy.infer(&matrix, &options)?.tensors[0].concrete(),
        Some(spec((3, 2)))
    );
    let inputs = [spec((4, 2, 3)), spec((1, 2))];
    assert_eq!(
        OpId::BatchMv.infer(&inputs, &options)?.tensors[0].concrete(),
        Some(spec((4, 3)))
    );
    Ok(())
}

#[test]
fn abstract_evaluation_runs_shape_rules_without_kernel_lookup() -> Result<()> {
    let exp = OpId::Exp.primitive();
    let inputs = [TensorSpec::new((2, 3), DType::I32, Device::Cpu)];
    let options = InferOptions::default();
    assert!(exp.infer(&inputs, &options).is_err());
    let out = exp.abstract_eval(&inputs, &options)?;
    assert_eq!(out.tensors[0].shape, [Some(2), Some(3)]);
    assert!(exp.abstract_eval(&[], &options).is_err());
    let matrix = TensorSpec::new((2, 2), DType::I32, Device::Cpu);
    let gram = OpId::GramInPlace.primitive();
    gram.abstract_eval(&[matrix.clone(), matrix], &options)?;
    Ok(())
}
