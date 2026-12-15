primitive! {
    StopGradient, infer Preserve, jvp Zero => emit(|_| Ok(None)),
    batch Unary, jet Zero, partial Fold, effects Pure,
}
