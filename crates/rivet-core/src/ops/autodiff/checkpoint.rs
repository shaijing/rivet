primitive! {
    Checkpoint, infer Specific, jvp Checkpoint => emit(|ctx| ctx.checkpoint()),
    batch Checkpoint, jet Inline, partial Runtime, effects Checkpoint,
}
