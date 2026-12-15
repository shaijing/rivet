primitive! {
    Less, infer Binary, jvp Zero => emit(|_| Ok(None)),
    batch Binary, jet Zero, partial Fold, effects Pure,
}
