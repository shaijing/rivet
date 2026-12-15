primitive! {
    Custom, infer Specific, jvp Custom => emit(|ctx| ctx.custom()),
    batch Custom, jet Custom, partial Runtime, effects Pure,
}
