primitive! {
    Random, infer Specific, jvp Zero => emit(|_| Ok(None)),
    batch Random, jet Zero, partial Runtime, effects Random,
}
