primitive! {
    LoopIndex, infer Preserve, jvp Zero => emit(|_| Ok(None)),
    batch Unary, jet Zero, partial Runtime, effects Guard,
}
