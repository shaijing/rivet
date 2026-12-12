//! Dense Jacobian blocks and directional curvature. Reverse and forward
//! sweeps share basis construction and the aligned batched-gradient writer.
use super::precision::transform_dtype;
use super::{
    AutogradError, AutogradErrorKind, TransformError, mode, transform::Batch, try_linearize_many,
    try_vjp_leaves,
};
use crate::{Error, Result, Tensor};

mod operator;
pub use operator::*;

const DEFAULT_CHUNK: usize = 16;
const DEFAULT_HESSIAN_BYTES: usize = 1 << 30;

type Fallible<T, E> = std::result::Result<T, TransformError<E>>;
type Blocks = Vec<Vec<Tensor>>;

fn core(err: TransformError<Error>) -> Error {
    match err {
        TransformError::Callback(e) | TransformError::Core(e) => e,
    }
}

fn nested<E>(err: TransformError<TransformError<E>>) -> TransformError<E> {
    match err {
        TransformError::Callback(e) => e,
        TransformError::Core(e) => TransformError::Core(e),
    }
}

fn check_chunk(op: &'static str, chunk_size: usize) -> Result<()> {
    if chunk_size == 0 {
        return Err(Error::InvalidArgument {
            op,
            reason: "chunk_size must be positive",
        });
    }
    Ok(())
}

// Always return [output][input]. Build one rectangular basis tile at a
// time and use zero-stride views for the inactive arguments or outputs.
fn sweep(
    inputs: &[Tensor],
    outputs: &[Tensor],
    chunk_size: usize,
    forward: bool,
    linear: Option<&super::Linearization>,
    apply: impl Fn(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Blocks> {
    let (sources, targets) = if forward {
        (inputs, outputs)
    } else {
        (outputs, inputs)
    };
    let mut blocks: Blocks = outputs
        .iter()
        .map(|_| Vec::with_capacity(inputs.len()))
        .collect();
    // Empty targets need shapes only. In particular an empty output
    // must never trigger an enormous input basis allocation.
    if targets.iter().all(|t| t.elem_count() == 0) {
        for (row, output) in blocks.iter_mut().zip(outputs) {
            for input in inputs {
                let mut shape = output.dims().to_vec();
                shape.extend_from_slice(input.dims());
                let t = if forward { output } else { input };
                row.push(Tensor::zeros(shape, transform_dtype(t), t.device())?);
            }
        }
        return Ok(blocks);
    }
    let mut directions = sources
        .iter()
        .map(|t| Tensor::zeros((), transform_dtype(t), t.device())?.broadcast_as(t.shape()))
        .collect::<Result<Vec<_>>>()?;
    let recording = !mode::active().id.is_eager();
    let map = if let Some(l) = linear
        && chunk_size > 1
        && sources.iter().any(|s| s.elem_count() > 1)
        && l.batch_restriction().is_none()
    {
        let map = l.verified()?;
        Some(if forward { map } else { map.transpose()? })
    } else {
        None
    };
    let mut runner = map
        .as_ref()
        .map(super::ir::linear::batched::BatchRunner::new);
    for (i, source) in sources.iter().enumerate() {
        let n = source.elem_count();
        let mut buffers = targets
            .iter()
            .map(|t| Batch::new(t.shape(), transform_dtype(t), n, recording))
            .collect::<Result<Vec<_>>>()?;
        let zero = directions[i].clone();
        for start in (0..n).step_by(chunk_size) {
            let width = chunk_size.min(n - start);
            let mut shape = Vec::with_capacity(source.rank() + 1);
            shape.push(width);
            shape.extend_from_slice(source.dims());
            let offset = isize::try_from(start).map_err(|_| Error::ShapeElementCountOverflow)?;
            let tile = Tensor::eye(width, n, offset, transform_dtype(source), source.device())?
                .reshape(shape)?;
            if let Some(batched) = &mut runner {
                let args = directions
                    .iter()
                    .enumerate()
                    .map(|(j, t)| {
                        if i == j {
                            return Ok(tile.clone());
                        }
                        let mut dims = vec![width];
                        dims.extend_from_slice(t.dims());
                        t.broadcast_as(dims)
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (buffer, value) in buffers.iter_mut().zip(batched.run(width, &args)?) {
                    buffer.append_chunk(value)?;
                }
                continue;
            }
            for lane in 0..width {
                directions[i] = tile.get(lane)?;
                for (buffer, value) in buffers.iter_mut().zip(apply(&directions)?) {
                    buffer.append(value)?;
                }
            }
            // The last direction is a view into this tile. Drop that view
            // before allocating the next one, even if the final row is empty.
            directions[i] = zero.clone();
            for buffer in &mut buffers {
                buffer.flush()?;
            }
        }
        for (j, (buffer, target)) in buffers.into_iter().zip(targets).enumerate() {
            let rows = buffer.finish(target.shape(), target.device(), n)?;
            let mut shape = source.dims().to_vec();
            shape.extend_from_slice(target.dims());
            let block = rows.reshape(shape)?;
            if forward {
                // Columns were assembled in input-major order. Permute the
                // two axis groups as a view, preserving order within each.
                let block = if source.rank() == 0 || target.rank() == 0 {
                    block
                } else {
                    let order = (source.rank()..block.rank())
                        .chain(0..source.rank())
                        .collect::<Vec<_>>();
                    block.permute(&order)?
                };
                blocks[j].push(block);
            } else {
                blocks[i].push(block);
            }
        }
    }
    Ok(blocks)
}

/// Evaluate `f` once and sweep the output basis with a reusable pullback.
/// Returns `[output][input]` blocks with output axes before input axes.
pub fn try_jacrev_many<F, E>(f: F, inputs: &[Tensor], chunk_size: usize) -> Fallible<Blocks, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    check_chunk("jacrev", chunk_size)?;
    let (outputs, linear) = try_linearize_many(f, inputs)?;
    Ok(sweep(
        inputs,
        &outputs,
        chunk_size,
        false,
        Some(&linear),
        |seeds| linear.transpose(seeds),
    )?)
}

/// Reverse Jacobian blocks with at most `chunk_size` basis rows in memory.
pub fn jacrev_many<F>(f: F, inputs: &[Tensor], chunk_size: usize) -> Result<Blocks>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_jacrev_many(f, inputs, chunk_size).map_err(core)
}

/// Evaluate `f` once and sweep the input basis with one linearization.
/// Returns `[output][input]` blocks with output axes before input axes.
pub fn try_jacfwd_many<F, E>(f: F, inputs: &[Tensor], chunk_size: usize) -> Fallible<Blocks, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    check_chunk("jacfwd", chunk_size)?;
    let (outputs, linear) = try_linearize_many(f, inputs)?;
    Ok(sweep(
        inputs,
        &outputs,
        chunk_size,
        true,
        Some(&linear),
        |directions| linear.apply(directions),
    )?)
}

/// Forward Jacobian blocks with at most `chunk_size` basis columns in memory.
pub fn jacfwd_many<F>(f: F, inputs: &[Tensor], chunk_size: usize) -> Result<Blocks>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_jacfwd_many(f, inputs, chunk_size).map_err(core)
}

fn gradient<F, E>(f: F, inputs: &[Tensor], op: &'static str) -> Fallible<Vec<Tensor>, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Tensor, E>,
{
    let (values, pullback) = try_vjp_leaves(|args| f(args).map(|value| vec![value]), inputs)?;
    let value = &values[0];
    if value.rank() != 0 {
        return Err(Error::Autograd(AutogradError {
            kind: AutogradErrorKind::SeedMismatch,
            op,
            dtype: value.dtype(),
            reason: format!("expected a scalar objective, got shape {:?}", value.dims()).into(),
        })
        .into());
    }
    Ok(pullback.apply_scalar()?)
}

/// Compute the Hessian-vector product of a scalar function with a fallible
/// callback. Directions retain enclosing transform dependencies without accumulating gradients.
pub fn try_hvp_many<F, E>(
    f: F,
    inputs: &[Tensor],
    directions: &[Tensor],
) -> Fallible<Vec<Tensor>, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Tensor, E>,
{
    if inputs.len() != directions.len() {
        return Err(Error::InvalidArgument {
            op: "hvp",
            reason: "expected one direction per input",
        }
        .into());
    }
    for (i, (x, v)) in inputs.iter().zip(directions).enumerate() {
        if x.shape() != v.shape()
            || transform_dtype(x) != v.dtype()
            || !x.device().same_device(v.device())
        {
            return Err(Error::Autograd(AutogradError {
                kind: AutogradErrorKind::SeedMismatch,
                op: "hvp",
                dtype: transform_dtype(x),
                reason: format!(
                    "direction {i} expected {:?} {} on {:?}, got {:?} {} on {:?}",
                    x.dims(),
                    transform_dtype(x).name(),
                    x.device(),
                    v.dims(),
                    v.dtype().name(),
                    v.device()
                )
                .into(),
            })
            .into());
        }
    }
    // The outer VJP computes grad(sum_i <grad_i f, v_i>) directly, including
    // differently typed inputs, without constructing the Hessian or scalar sum.
    let (_, pullback) = try_vjp_leaves(|args| gradient(f, args, "hvp"), inputs).map_err(nested)?;
    Ok(pullback.apply(directions)?)
}

/// Hessian-vector product for multiple positional inputs. The result follows
/// input order, with zeros for unused arguments.
pub fn hvp_many<F>(f: F, inputs: &[Tensor], directions: &[Tensor]) -> Result<Vec<Tensor>>
where
    F: FnOnce(&[Tensor]) -> Result<Tensor>,
{
    try_hvp_many(f, inputs, directions).map_err(core)
}

fn check_hessian_size(
    inputs: &[Tensor],
    outputs: Option<&[Tensor]>,
    max_bytes: usize,
) -> Result<()> {
    let overflow = || Error::InvalidArgument {
        op: "hessian",
        reason: "dense Hessian exceeds max_bytes or addressable storage",
    };
    let elements = match outputs {
        Some(ys) => ys.iter().try_fold(0usize, |n, y| {
            n.checked_add(y.elem_count()).ok_or_else(overflow)
        })?,
        None => 1,
    };
    if elements == 0 {
        return Ok(());
    }
    let mut rows = 0usize;
    let mut bytes = 0usize;
    for input in inputs {
        let n = input.elem_count();
        rows = rows.checked_add(n).ok_or_else(overflow)?;
        bytes = bytes
            .checked_add(
                n.checked_mul(transform_dtype(input).size_in_bytes())
                    .ok_or_else(overflow)?,
            )
            .ok_or_else(overflow)?;
    }
    if rows
        .checked_mul(bytes)
        .and_then(|b| b.checked_mul(elements))
        .is_none_or(|n| n > max_bytes || n > isize::MAX as usize)
    {
        return Err(overflow());
    }
    Ok(())
}

/// Forward-over-reverse for multiple tensor outputs. Each output has a
/// matrix of input blocks with axes [output, first input, second input].
/// The callback runs once. The complete result budget is validated after
/// output shapes are known, before allocating either basis.
pub fn try_hessian_outputs<F, E>(
    f: F,
    inputs: &[Tensor],
    chunk_size: usize,
    max_bytes: usize,
) -> Fallible<Vec<Blocks>, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Vec<Tensor>, E>,
{
    check_chunk("hessian", chunk_size)?;
    let mut count = 0;
    let rows = try_jacfwd_many(
        |args| {
            let (values, pullback) = try_vjp_leaves(f, args)?;
            count = values.len();
            check_hessian_size(args, Some(&values), max_bytes)?;
            if values.len() == 1 && values[0].rank() == 0 {
                return Ok(pullback.apply_scalar()?);
            }
            let jacobian = sweep(args, &values, chunk_size, false, None, |seed| {
                pullback.apply(seed)
            })?;
            Ok(jacobian.into_iter().flatten().collect())
        },
        inputs,
        chunk_size,
    )
    .map_err(nested)?;
    let mut rows = rows.into_iter();
    Ok((0..count)
        .map(|_| rows.by_ref().take(inputs.len()).collect())
        .collect())
}

/// Return blocks indexed by output, first input and second input.
pub fn hessian_outputs<F>(
    f: F,
    inputs: &[Tensor],
    chunk_size: usize,
    max_bytes: usize,
) -> Result<Vec<Blocks>>
where
    F: FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
{
    try_hessian_outputs(f, inputs, chunk_size, max_bytes).map_err(core)
}

/// Single-output compatibility entry point. Preflight the size of one
/// output element before invoking the callback, then check all output axes.
/// Use [try_hessian_outputs] for a zero-byte empty-output budget.
pub fn try_hessian_many<F, E>(
    f: F,
    inputs: &[Tensor],
    chunk_size: usize,
    max_bytes: usize,
) -> Fallible<Blocks, E>
where
    F: FnOnce(&[Tensor]) -> std::result::Result<Tensor, E>,
{
    check_chunk("hessian", chunk_size)?;
    check_hessian_size(inputs, None, max_bytes)?;
    let mut result =
        try_hessian_outputs(|xs| f(xs).map(|y| vec![y]), inputs, chunk_size, max_bytes)?;
    Ok(result.remove(0))
}

/// Block `[i][j]` is the Jacobian of gradient i with respect to input j.
pub fn hessian_many<F>(
    f: F,
    inputs: &[Tensor],
    chunk_size: usize,
    max_bytes: usize,
) -> Result<Blocks>
where
    F: FnOnce(&[Tensor]) -> Result<Tensor>,
{
    try_hessian_many(f, inputs, chunk_size, max_bytes).map_err(core)
}

/// Compute a Hessian-vector product without allocating a dense Hessian.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::hvp};
/// let x = Tensor::from_slice(&[2f64, 3.], 2, &Device::Cpu)?;
/// let action = hvp(|t| t.square()?.sum_all(), &x, &x)?;
/// assert_eq!(action.to_vec::<f64>()?, [4., 6.]);
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn hvp<F>(f: F, x: &Tensor, direction: &Tensor) -> Result<Tensor>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    let mut answer = hvp_many(
        |p| f(&p[0]),
        std::slice::from_ref(x),
        std::slice::from_ref(direction),
    )?;
    Ok(answer.pop().expect("one input"))
}

fn single(mut blocks: Blocks) -> Tensor {
    blocks.pop().expect("one output").pop().expect("one input")
}

/// Transform a single-input, single-output function into its reverse Jacobian.
pub fn jacrev<F>(f: F) -> impl Fn(&Tensor) -> Result<Tensor>
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    move |x| {
        jacrev_many(
            |p| Ok(vec![f(&p[0])?]),
            std::slice::from_ref(x),
            DEFAULT_CHUNK,
        )
        .map(single)
    }
}

/// Transform a single-input, single-output function into its forward Jacobian.
pub fn jacfwd<F>(f: F) -> impl Fn(&Tensor) -> Result<Tensor>
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    move |x| {
        jacfwd_many(
            |p| Ok(vec![f(&p[0])?]),
            std::slice::from_ref(x),
            DEFAULT_CHUNK,
        )
        .map(single)
    }
}

/// Transform a tensor function into its output-major dense Hessian. The default result
/// budget is 1 GiB. Use [`hessian_many`] to choose a different budget.
pub fn hessian<F>(f: F) -> impl Fn(&Tensor) -> Result<Tensor>
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    move |x| {
        hessian_outputs(
            |p| Ok(vec![f(&p[0])?]),
            std::slice::from_ref(x),
            DEFAULT_CHUNK,
            DEFAULT_HESSIAN_BYTES,
        )
        .map(|mut outputs| single(outputs.remove(0)))
    }
}
