//! Shape adjoints shared by eager tape fragments and Pliron transforms.
//! No IR context or runtime tensor is required for these operations.
#[derive(Clone, Copy)]
pub enum ShapeAction<'a> {
    Permute(&'a [usize]),
    Reduce(&'a [usize], bool),
    Broadcast,
    Reshape,
}

/// Emit the inverse shape operations of a previously checked action.
pub fn shape_adjoint<E>(
    input: &[usize],
    output: &[usize],
    action: ShapeAction<'_>,
    mut emit: impl FnMut(ShapeAction<'_>, &[usize]) -> Result<(), E>,
) -> Result<(), E> {
    use ShapeAction::*;
    match action {
        Reshape => emit(Reshape, input),
        Permute(axes) => {
            let mut inverse = vec![0; axes.len()];
            for (i, &a) in axes.iter().enumerate() {
                inverse[a] = i;
            }
            emit(Permute(&inverse), input)
        }
        Reduce(axes, keep) => {
            if !keep && !output.is_empty() {
                let mut dims = input.to_vec();
                for &a in axes {
                    dims[a] = 1;
                }
                emit(Reshape, &dims)?;
            }
            emit(Broadcast, input)
        }
        Broadcast => {
            let leading = output.len() - input.len();
            let axes = (0..output.len())
                .filter(|&i| i < leading || output[i] != input[i - leading])
                .collect::<Vec<_>>();
            if !axes.is_empty() {
                if leading == 0 {
                    emit(Reduce(&axes, true), input)?
                } else {
                    let mut dims = vec![1; leading];
                    dims.extend_from_slice(input);
                    emit(Reduce(&axes, true), &dims)?;
                }
            }
            if leading > 0 {
                emit(Reshape, input)?
            }
            Ok(())
        }
    }
}
