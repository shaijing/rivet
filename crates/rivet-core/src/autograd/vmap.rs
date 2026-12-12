//! Axis mapping through differentiable slices and stacks. Each invocation
//! owns its lanes and result buffers, including inside nested transforms.
pub(crate) mod randomness;

use super::{TensorTree, TransformError};
use crate::{Error, Result, Tensor};

/// Policy for Rivet generator draws made inside a mapped function.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VmapRandomness {
    /// Reject random draws without advancing the generator.
    #[default]
    Error,
    /// Replay the same stream for each lane.
    Same,
    /// Derive a distinct stream for each logical lane.
    Different,
}

/// One input axis per argument and one insertion axis per output tensor
/// leaf. A single axis applies to all arguments or leaves on that side.
/// An input with no axis is shared by all lanes.
#[derive(Clone, Debug)]
pub struct VmapOptions {
    pub in_axes: Vec<Option<isize>>,
    pub out_axes: Vec<isize>,
    pub randomness: VmapRandomness,
}

impl Default for VmapOptions {
    fn default() -> Self {
        Self {
            in_axes: vec![Some(0)],
            out_axes: vec![0],
            randomness: VmapRandomness::Error,
        }
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidArgument { op: "vmap", reason }
}

/// Map a unary Tensor function over the leading axis, stacking along axis 0.
///
/// ```
/// use rivet_core::{Device, Tensor, autograd::{grad, vmap}};
/// let x = Tensor::from_slice(&[1f64, 2., 3., 4.], [2, 2], &Device::Cpu)?;
/// let each = vmap(grad(|row| row.square()?.sum_all()));
/// assert_eq!(each(&x)?.to_vec::<f64>()?, [2., 4., 6., 8.]);
/// # Ok::<(), rivet_core::Error>(())
/// ```
pub fn vmap<F>(f: F) -> impl Fn(&Tensor) -> Result<Tensor>
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    let options = VmapOptions::default();
    move |x| vmap_with(|lane| f(&lane[0]), std::slice::from_ref(x), &options)
}

/// Map a function over one or more axes with shared operands and structured
/// results. An empty batch calls the function on one zero-valued prototype
/// for shape inference, then returns an empty slice at each output axis.
pub fn vmap_with<F, T>(f: F, inputs: &[Tensor], options: &VmapOptions) -> Result<T>
where
    F: FnMut(&[Tensor]) -> Result<T>,
    T: TensorTree,
{
    try_vmap(f, inputs, options).map_err(|err| match err {
        TransformError::Core(e) | TransformError::Callback(e) => e,
    })
}

/// Equivalent to [`vmap_with`] while preserving foreign callback failures.
pub fn try_vmap<F, T, E>(
    mut f: F,
    inputs: &[Tensor],
    options: &VmapOptions,
) -> std::result::Result<T, TransformError<E>>
where
    F: FnMut(&[Tensor]) -> std::result::Result<T, E>,
    T: TensorTree,
{
    let (n, dims) = mapped_dimensions(inputs, &options.in_axes)?;
    let _scope = randomness::enter(options.randomness, n == 0);
    let mut args = Vec::with_capacity(inputs.len());
    let mut columns: Vec<(usize, Vec<Tensor>)> = Vec::new();
    let mut spec = None;
    for index in 0..n.max(1) {
        args.clear();
        for (x, dim) in inputs.iter().zip(&dims) {
            args.push(match *dim {
                Some(axis) if n == 0 => x.sum(axis)?,
                Some(0) => x.get(index)?,
                Some(axis) => x.get_on_dim(axis, index)?,
                None => x.clone(),
            });
        }
        randomness::start(index);
        let result = f(&args).map_err(TransformError::Callback)?;
        randomness::finish()?;
        if let Some(schema) = &spec {
            let mut iter = columns.iter_mut();
            let mut extra = false;
            result.visit_tensors(schema, &mut |t| {
                if let Some((_, column)) = iter.next() {
                    column.push(t.clone());
                } else {
                    extra = true;
                }
            })?;
            if extra || iter.len() != 0 {
                return Err(invalid("mapped callback changed the number of output tensors").into());
            }
        } else {
            let mut leaves = Vec::new();
            spec = Some(result.flatten(&mut leaves));
            if leaves.is_empty()
                || (options.out_axes.len() != 1 && options.out_axes.len() != leaves.len())
            {
                return Err(invalid("expected one output axis per tensor or a shared axis").into());
            }
            for (i, t) in leaves.into_iter().enumerate() {
                let axis = if options.out_axes.len() == 1 {
                    options.out_axes[0]
                } else {
                    options.out_axes[i]
                };
                let dim = t.normalize_insert_axis(axis)?;
                let mut column = Vec::new();
                column
                    .try_reserve_exact(n.max(1))
                    .map_err(|_| Error::ShapeElementCountOverflow)?;
                column.push(t);
                columns.push((dim, column));
            }
        }
    }
    let mut outputs = Vec::with_capacity(columns.len());
    for (dim, values) in columns {
        let out = if n == 0 {
            values[0].unsqueeze(dim)?.narrow(dim, 0, 0)?
        } else {
            Tensor::stack(&values.iter().collect::<Vec<_>>(), dim)?
        };
        outputs.push(out);
    }
    let mut values = outputs.into_iter();
    let output = T::unflatten(
        &spec.expect("one prototype even for empty batches"),
        &mut values,
    )?;
    if values.len() != 0 {
        return Err(invalid("unused tensor leaves after vmap reconstruction").into());
    }
    Ok(output)
}

fn mapped_dimensions(
    inputs: &[Tensor],
    axes: &[Option<isize>],
) -> Result<(usize, Vec<Option<usize>>)> {
    if inputs.is_empty() || (axes.len() != 1 && axes.len() != inputs.len()) {
        return Err(invalid(
            "expected one input axis per argument or a shared axis",
        ));
    }
    let mut extent = None;
    let mut dims = Vec::with_capacity(inputs.len());
    for (i, x) in inputs.iter().enumerate() {
        let axis = if axes.len() == 1 { axes[0] } else { axes[i] };
        let dim = axis.map(|a| x.normalize_axis(a)).transpose()?;
        if let Some(d) = dim {
            let n = x.dims()[d];
            if extent.replace(n).is_some_and(|size| size != n) {
                return Err(invalid("all mapped dimensions must have the same length"));
            }
        }
        dims.push(dim);
    }
    let n = extent.ok_or_else(|| invalid("expected at least one mapped input"))?;
    Ok((n, dims))
}

/// Run a user batch rule once, including for a zero-length batch. Its
/// arguments are the batch length, mapped flags and inputs with every
/// mapped axis moved to the front. The result flags follow flattened
/// tensor leaves. A single flag or axis applies to every leaf.
///
/// A mapped result must have a leading dimension of the batch length.
/// An unmapped result is broadcast at its requested axis or left shared
/// for None. Stateful random draws are rejected inside a batch rule.
pub fn custom_vmap<F, T>(
    rule: F,
    inputs: &[Tensor],
    in_axes: &[Option<isize>],
    out_axes: &[Option<isize>],
) -> Result<T>
where
    F: FnOnce(usize, &[bool], &[Tensor]) -> Result<(T, Vec<bool>)>,
    T: TensorTree,
{
    try_custom_vmap(
        |n, flags, args| {
            rule(n, flags, args).map(|(value, mapped)| (value, mapped, out_axes.to_vec()))
        },
        inputs,
        in_axes,
    )
    .map_err(|e| match e {
        TransformError::Core(e) | TransformError::Callback(e) => e,
    })
}

/// Foreign callback adapter for [custom_vmap]. The callback also returns
/// the requested output axes after expanding them against the output tree.
pub fn try_custom_vmap<F, T, E>(
    rule: F,
    inputs: &[Tensor],
    in_axes: &[Option<isize>],
) -> std::result::Result<T, TransformError<E>>
where
    F: FnOnce(
        usize,
        &[bool],
        &[Tensor],
    ) -> std::result::Result<(T, Vec<bool>, Vec<Option<isize>>), E>,
    T: TensorTree,
{
    let (size, dims) = mapped_dimensions(inputs, in_axes)?;
    let flags = dims.iter().map(Option::is_some).collect::<Vec<_>>();
    let args = inputs
        .iter()
        .zip(dims)
        .map(|(x, d)| match d {
            None | Some(0) => Ok(x.clone()),
            Some(axis) => x.movedim(axis as isize, 0),
        })
        .collect::<Result<Vec<_>>>()?;
    let _scope = randomness::enter(VmapRandomness::Error, size == 0);
    let (result, mapped, axes) = rule(size, &flags, &args).map_err(TransformError::Callback)?;
    randomness::finish()?;
    let mut leaves = Vec::new();
    let spec = result.flatten(&mut leaves);
    if mapped.len() != 1 && mapped.len() != leaves.len() {
        return Err(invalid("custom batch rule needs one mapped flag per output").into());
    }
    if axes.len() != 1 && axes.len() != leaves.len() {
        return Err(invalid("custom batch rule needs one axis per output").into());
    }
    for ((value, &batched), &axis) in leaves
        .iter_mut()
        .zip(mapped.iter().cycle())
        .zip(axes.iter().cycle())
    {
        if batched {
            if value.dims().first() != Some(&size) {
                return Err(invalid(
                    "custom batch rule returned an invalid leading batch dimension",
                )
                .into());
            }
            let axis =
                axis.ok_or_else(|| invalid("mapped custom output requires an output axis"))?;
            if axis != 0 {
                *value = value.movedim(0, axis)?;
            }
        } else if let Some(axis) = axis {
            let dim = value.normalize_insert_axis(axis)?;
            let mut shape = value.dims().to_vec();
            shape.insert(dim, size);
            *value = value.unsqueeze(dim)?.broadcast_as(shape)?;
        }
    }
    let mut leaves = leaves.into_iter();
    let result = T::unflatten(&spec, &mut leaves)?;
    if leaves.len() != 0 {
        return Err(invalid("unused tensor leaves after custom vmap reconstruction").into());
    }
    Ok(result)
}
