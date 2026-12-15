primitive! {
    Constant, infer Specific, jvp Zero => emit(|_| Ok(None)),
    batch Shared, jet Zero, partial Fold, effects Pure,
}
