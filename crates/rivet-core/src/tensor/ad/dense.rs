//! Dense derivative blocks are ordered by output leaf, then input leaf.
//! The last axes of each block correspond to the input shape.

use crate::tensor::ad::{
    DiffValue, invalid,
    linear::{Program, zeros},
    linearize,
};
use crate::{Result, Tensor, TensorSpec};

/// Rebuild the shape of a collection with one derivative block per leaf.
pub trait DerivativeTree: DiffValue {
    type Mapped<T>;
    fn from_blocks<T>(blocks: Vec<T>) -> Result<Self::Mapped<T>>;
}

impl DerivativeTree for Tensor {
    type Mapped<T> = T;
    fn from_blocks<T>(blocks: Vec<T>) -> Result<T> {
        let [only] = array(blocks)?;
        Ok(only)
    }
}
fn array<T, const N: usize>(blocks: Vec<T>) -> Result<[T; N]> {
    blocks
        .try_into()
        .map_err(|_| invalid("wrong number of derivative blocks"))
}
impl<const N: usize> DerivativeTree for [Tensor; N] {
    type Mapped<T> = [T; N];
    fn from_blocks<T>(blocks: Vec<T>) -> Result<Self::Mapped<T>> {
        array(blocks)
    }
}
impl DerivativeTree for Vec<Tensor> {
    type Mapped<T> = Vec<T>;
    fn from_blocks<T>(blocks: Vec<T>) -> Result<Vec<T>> {
        Ok(blocks)
    }
}
impl DerivativeTree for (Tensor, Tensor) {
    type Mapped<T> = (T, T);
    fn from_blocks<T>(blocks: Vec<T>) -> Result<Self::Mapped<T>> {
        let [a, b] = array(blocks)?;
        Ok((a, b))
    }
}
impl DerivativeTree for (Tensor, Tensor, Tensor) {
    type Mapped<T> = (T, T, T);
    fn from_blocks<T>(blocks: Vec<T>) -> Result<Self::Mapped<T>> {
        let [a, b, c] = array(blocks)?;
        Ok((a, b, c))
    }
}

fn assemble(parts: &[Tensor], x: &TensorSpec, y: &TensorSpec, forward: bool) -> Result<Tensor> {
    let shape: Vec<_> = y
        .shape
        .dims()
        .iter()
        .chain(x.shape.dims())
        .copied()
        .collect();
    let spec = if forward { y } else { x };
    if parts.is_empty() || shape.contains(&0) {
        return Tensor::zeros(shape, spec.dtype, &spec.device);
    }
    if parts.len() == 1 {
        return parts[0].reshape(shape);
    }
    let axis = if forward { y.shape.rank() } else { 0 };
    Tensor::stack(&parts.iter().collect::<Vec<_>>(), axis)?.reshape(shape)
}

impl Program {
    fn dense(&self, forward: bool) -> Result<Vec<Vec<Tensor>>> {
        if self.outputs.iter().any(|y| !y.dtype.is_float()) {
            return Err(invalid("dense derivatives require floating-point outputs"));
        }
        let (sources, targets) = if forward {
            (&self.inputs, &self.outputs)
        } else {
            (&self.outputs, &self.inputs)
        };
        let mut rows: Vec<Vec<_>> = self
            .outputs
            .iter()
            .map(|_| Vec::with_capacity(self.inputs.len()))
            .collect();
        // Only one basis direction is live at a time. Reuse the same
        // linearization and the zero seeds for all other leaves.
        let mut seeds = sources.iter().map(zeros).collect::<Result<Vec<_>>>()?;
        for (i, source) in sources.iter().enumerate() {
            let n = source.shape.elem_count();
            let mut pieces: Vec<Vec<Tensor>> = targets.iter().map(|_| Vec::new()).collect();
            let unit = Tensor::ones(1, source.dtype, &source.device)?;
            let zero = seeds[i].clone();
            for j in 0..n {
                seeds[i] =
                    super::linear::zero_pad(&unit, 0, j, n - 1 - j)?.reshape(&source.shape)?;
                let values = if forward {
                    self.push(seeds.clone())?
                } else {
                    self.pull(seeds.clone())?
                };
                for (dst, value) in pieces.iter_mut().zip(values) {
                    dst.push(value);
                }
            }
            seeds[i] = zero;
            for (k, parts) in pieces.into_iter().enumerate() {
                let (row, col) = if forward { (k, i) } else { (i, k) };
                rows[row].push(assemble(
                    &parts,
                    &self.inputs[col],
                    &self.outputs[row],
                    forward,
                )?);
            }
        }
        Ok(rows)
    }
}

fn jacobian<I: DiffValue, O: DerivativeTree>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
    forward: bool,
) -> Result<O::Mapped<I>> {
    let (_, map) = linearize(f, x)?;
    O::from_blocks(
        map.program
            .dense(forward)?
            .into_iter()
            .map(I::from_tensors)
            .collect::<Result<_>>()?,
    )
}

/// Form Jacobian columns with forward-mode directions. Each block has
/// shape output_shape + input_shape and the output dtype and device.
pub fn jacfwd<I: DiffValue, O: DerivativeTree>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
) -> Result<O::Mapped<I>> {
    jacobian(f, x, true)
}
/// Form Jacobian rows with pullbacks. Each block uses the input dtype and device.
pub fn jacrev<I: DiffValue, O: DerivativeTree>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
) -> Result<O::Mapped<I>> {
    jacobian(f, x, false)
}

/// Differentiate the reverse Jacobian in forward mode, preserving the
/// output tree followed by two copies of the input tree.
pub fn hessian<I: DerivativeTree, O: DerivativeTree>(
    f: impl FnOnce(&I) -> Result<O>,
    x: &I,
) -> Result<O::Mapped<I::Mapped<I>>> {
    let mut outputs = 0;
    let first = |v: &I| {
        let (_, map) = linearize(f, v)?;
        let rows = map.program.dense(false)?;
        outputs = rows.len();
        Ok(rows.into_iter().flatten().collect::<Vec<_>>())
    };
    let mut blocks = jacfwd(first, x)?.into_iter();
    let n = x.tensors().len();
    O::from_blocks(
        (0..outputs)
            .map(|_| I::from_blocks(blocks.by_ref().take(n).collect()))
            .collect::<Result<_>>()?,
    )
}
