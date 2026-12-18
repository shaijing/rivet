//! The linear part of a JVP. Every instruction has a forward action and
//! its transpose. Only residual coefficients survive the primal evaluation.
use super::{Tangent, invalid};
use crate::{DType, Result, Shape, Tensor, TensorSpec};
use std::sync::{Arc, Mutex};

#[derive(Debug)]
pub(super) enum Op {
    Kernel(Kernel),
    Transfer(crate::Device, crate::Device),
    Index {
        shape: Shape,
        indices: Tensor,
        axis: usize,
        gather: bool,
    },
    BasicSlice(Shape, Vec<crate::TensorIndex>),
    Triangle {
        upper: bool,
        offset: isize,
    },
    Scale(f64),
    Select {
        mask: Tensor,
        left: bool,
    },
    Flip(Vec<usize>),
    Cumsum(usize),
    Mul(Tensor),
    Div(Tensor),
    Reshape(Shape, Shape),
    Broadcast(Shape, Shape),
    Permute(Vec<usize>),
    Reduce {
        shape: Shape,
        axes: Vec<isize>,
        keep: bool,
        mean: bool,
    },
    Slice {
        axis: usize,
        start: usize,
        len: usize,
        full: usize,
    },
    Pad {
        axis: usize,
        left: usize,
        right: usize,
        len: usize,
    },
    Cast(DType, DType),
    Matmul {
        other: Tensor,
        shape: Shape,
        left: bool,
        batch: bool,
    },
    Dot(Tensor),
}

fn unbroadcast(x: &Tensor, shape: &Shape) -> Result<Tensor> {
    if x.shape() == shape {
        return Ok(x.clone());
    }
    let offset = x.rank() - shape.rank();
    let axes: Vec<_> = x
        .dims()
        .iter()
        .enumerate()
        .filter_map(|(i, &n)| {
            (i < offset || (shape.dims()[i - offset] == 1 && n != 1)).then_some(i as isize)
        })
        .collect();
    x.sum_dims(&axes, true)?.reshape(shape)
}

impl Op {
    fn run(&self, x: &Tensor, transpose: bool) -> Result<Tensor> {
        match self {
            Self::Select { mask, left } => {
                let zero = x.zeros_like()?;
                if *left {
                    mask.where_cond(x, &zero)
                } else {
                    mask.where_cond(&zero, x)
                }
            }
            Self::Flip(axes) => x.flip(axes),
            Self::Cumsum(axis) if transpose && x.rank() != 0 => {
                x.flip(&[*axis])?.cumsum(*axis)?.flip(&[*axis])
            }
            Self::Cumsum(axis) => x.cumsum(*axis),
            Self::Transfer(from, to) => x.to_device(if transpose { from } else { to }),
            Self::BasicSlice(shape, indices) => {
                if transpose {
                    Tensor::zeros(shape, x.dtype(), x.device())?.slice_assign(indices, x)
                } else {
                    x.slice(indices)
                }
            }
            Self::Triangle { upper, offset } => {
                if *upper {
                    x.triu(*offset)
                } else {
                    x.tril(*offset)
                }
            }
            Self::Index {
                shape,
                indices,
                axis,
                gather,
            } => {
                if !transpose {
                    return if *gather {
                        x.gather(indices, *axis)
                    } else {
                        x.index_select(indices, *axis)
                    };
                }
                if !gather {
                    return Tensor::zeros(shape, x.dtype(), x.device())?
                        .index_add(indices, x, *axis);
                }
                // Gather can restrict non-indexed axes. Scatter into the common
                // prefix, then restore any unselected suffixes with zeros.
                let mut dims = x.dims().to_vec();
                dims[*axis] = shape.dims()[*axis];
                let mut out =
                    Tensor::zeros(dims, x.dtype(), x.device())?.scatter_add(indices, x, *axis)?;
                for (i, &n) in shape.dims().iter().enumerate() {
                    let pad = n - out.dim(i)?;
                    if pad > 0 {
                        out = zero_pad(&out, i, 0, pad)?
                    }
                }
                Ok(out)
            }
            Self::Kernel(k) => k.run(x, transpose),
            Self::Scale(2.) => x.add(x),
            Self::Scale(k) => x.affine(*k, 0.),
            Self::Mul(a) if x.shape() == a.shape() => x.mul(a),
            Self::Div(a) if x.shape() == a.shape() => x.div(a),
            Self::Mul(a) => x.broadcast_mul(a),
            Self::Div(a) => x.broadcast_div(a),
            Self::Reshape(a, b) => x.reshape(if transpose { a } else { b }),
            Self::Broadcast(a, b) => {
                if transpose {
                    unbroadcast(x, a)
                } else {
                    x.broadcast_as(b)
                }
            }
            Self::Permute(dims) => {
                if !transpose {
                    return x.permute(dims);
                }
                let mut inverse = vec![0; dims.len()];
                for (i, &d) in dims.iter().enumerate() {
                    inverse[d] = i;
                }
                x.permute(&inverse)
            }
            Self::Reduce {
                shape,
                axes,
                keep,
                mean,
            } => {
                if !transpose {
                    return if *mean {
                        x.mean_dims(axes, *keep)
                    } else {
                        x.sum_dims(axes, *keep)
                    };
                }
                let mut dims = shape.dims().to_vec();
                let mut scale = 1.;
                for &d in axes {
                    scale *= dims[d as usize] as f64;
                    dims[d as usize] = 1;
                }
                let expanded = x.reshape(dims)?.broadcast_as(shape)?;
                if *mean && scale != 0. {
                    expanded.affine(1. / scale, 0.)
                } else {
                    Ok(expanded)
                }
            }
            Self::Slice {
                axis,
                start,
                len,
                full,
            } => {
                if transpose {
                    zero_pad(x, *axis, *start, full - start - len)
                } else {
                    x.narrow(*axis, *start, *len)
                }
            }
            Self::Pad {
                axis,
                left,
                right,
                len,
            } => {
                if transpose {
                    x.narrow(*axis, *left, *len)
                } else {
                    zero_pad(x, *axis, *left, *right)
                }
            }
            Self::Cast(a, b) => x.to_dtype(if transpose { *a } else { *b }),
            Self::Dot(other) => {
                if transpose {
                    x.broadcast_mul(other)
                } else {
                    x.dot(other)
                }
            }
            Self::Matmul {
                other,
                shape,
                left,
                batch,
            } => {
                let mm = |a: &Tensor, b: &Tensor| {
                    if *batch {
                        a.broadcast_matmul(b)
                    } else {
                        a.matmul(b)
                    }
                };
                let factor = if transpose { other.t()? } else { other.clone() };
                let y = if *left {
                    mm(x, &factor)?
                } else {
                    mm(&factor, x)?
                };
                if transpose {
                    unbroadcast(&y, shape)
                } else {
                    Ok(y)
                }
            }
        }
    }
}

#[derive(Debug)]
pub(super) enum Step {
    Input,
    Apply(usize, Op),
    Add(usize, usize),
}
pub(super) type Tape = Arc<Mutex<Vec<Step>>>;

#[derive(Clone)]
pub(in crate::tensor) struct Variable {
    pub(super) index: usize,
    pub(super) tape: Tape,
}

impl std::fmt::Debug for Variable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Variable").field(&self.index).finish()
    }
}

impl Variable {
    fn append(&self, step: Step) -> Result<Tangent> {
        let mut steps = self
            .tape
            .lock()
            .map_err(|_| invalid("linearization interrupted"))?;
        let index = steps.len();
        steps.push(step);
        Ok(Tangent::Linear(Self {
            index,
            tape: self.tape.clone(),
        }))
    }
}

impl Tangent {
    pub(super) fn map(self, op: Op) -> Result<Self> {
        // Identity maps add no mathematical dependence, but would
        // otherwise be replayed at every nested differentiation level.
        match &op {
            Op::Scale(1.) => return Ok(self),
            Op::Broadcast(a, b) | Op::Reshape(a, b) if a == b => return Ok(self),
            Op::Cast(a, b) if a == b => return Ok(self),
            _ => (),
        }
        match self {
            Self::Zero => Ok(Self::Zero),
            Self::Value(x) => op.run(&x, false).map(Self::Value),
            Self::Linear(x) => x.append(Step::Apply(x.index, op)),
        }
    }
    pub(super) fn add(self, other: Self) -> Result<Self> {
        match (self, other) {
            (Self::Zero, x) | (x, Self::Zero) => Ok(x),
            (Self::Value(x), Self::Value(y)) => x.add(&y).map(Self::Value),
            (Self::Linear(x), Self::Linear(y)) if Arc::ptr_eq(&x.tape, &y.tape) => {
                if x.index == y.index {
                    x.append(Step::Apply(x.index, Op::Scale(2.)))
                } else {
                    x.append(Step::Add(x.index, y.index))
                }
            }
            _ => Err(invalid("incompatible tangent scopes")),
        }
    }
}

// CUDA supports concatenation but has no general padding kernel. Build
// basis directions and adjoints on the original device in either case.
pub(super) fn zero_pad(x: &Tensor, axis: usize, left: usize, right: usize) -> Result<Tensor> {
    if left == 0 && right == 0 {
        return Ok(x.clone());
    }
    if x.device().is_native_cpu() || x.device().backend() == crate::BackendKind::Xla {
        return x.pad_with_zeros(axis, left, right);
    }
    let pad = |width| {
        let mut shape = x.dims().to_vec();
        shape[axis] = width;
        Tensor::zeros(shape, x.dtype(), x.device())
    };
    match (left, right) {
        (0, n) => Tensor::cat(&[x, &pad(n)?], axis),
        (n, 0) => Tensor::cat(&[&pad(n)?, x], axis),
        (l, r) => Tensor::cat(&[&pad(l)?, x, &pad(r)?], axis),
    }
}

pub(super) fn zeros(s: &TensorSpec) -> Result<Tensor> {
    Tensor::zeros(&s.shape, s.dtype, &s.device)
}

pub(super) struct Program {
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
    steps: Vec<Step>,
    roots: Vec<Option<usize>>,
    last_use: Vec<usize>,
}

fn accumulate(dst: &mut Option<Tensor>, value: Tensor) -> Result<()> {
    *dst = Some(match dst.take() {
        Some(x) => x.add(&value)?,
        None => value,
    });
    Ok(())
}

impl Program {
    // Drop residuals for discarded results, keeping input slots stable even
    // when their only use was in a dead branch.
    pub(super) fn new(
        inputs: Vec<TensorSpec>,
        outputs: Vec<TensorSpec>,
        mut steps: Vec<Step>,
        mut roots: Vec<Option<usize>>,
    ) -> Self {
        let mut live = vec![false; steps.len()];
        for &i in roots.iter().flatten() {
            live[i] = true;
        }
        for (i, step) in steps.iter().enumerate().rev() {
            if !live[i] {
                continue;
            }
            match step {
                Step::Input => (),
                Step::Apply(src, _) => live[*src] = true,
                Step::Add(a, b) => {
                    live[*a] = true;
                    live[*b] = true;
                }
            }
        }
        live[..inputs.len()].fill(true);
        if live.contains(&false) {
            let mut indices = Vec::with_capacity(steps.len());
            let mut next = 0;
            steps.retain_mut(|step| {
                let retain = live[indices.len()];
                indices.push(next);
                if retain {
                    next += 1;
                    match step {
                        Step::Input => (),
                        Step::Apply(src, _) => *src = indices[*src],
                        Step::Add(a, b) => {
                            *a = indices[*a];
                            *b = indices[*b];
                        }
                    }
                }
                retain
            });
            for i in roots.iter_mut().flatten() {
                *i = indices[*i];
            }
        }
        // Compute liveness once for every subsequent push. Outputs are
        // retained even when the same node is consumed by a later operation.
        let mut last_use = vec![0; steps.len()];
        for (i, step) in steps.iter().enumerate() {
            match step {
                Step::Input => (),
                Step::Apply(src, _) => last_use[*src] = i,
                Step::Add(a, b) => {
                    last_use[*a] = i;
                    last_use[*b] = i;
                }
            }
        }
        for &i in roots.iter().flatten() {
            last_use[i] = steps.len();
        }
        Self {
            inputs,
            outputs,
            steps,
            roots,
            last_use,
        }
    }

    pub fn push(&self, xs: Vec<Tensor>) -> Result<Vec<Tensor>> {
        let mut values: Vec<Option<Tensor>> = Vec::with_capacity(self.steps.len());
        values.extend(
            xs.into_iter()
                .enumerate()
                .map(|(i, t)| (self.last_use[i] != 0).then_some(t)),
        );
        for (i, step) in self.steps.iter().enumerate().skip(self.inputs.len()) {
            let read = |j: usize| {
                values[j]
                    .as_ref()
                    .ok_or_else(|| invalid("missing linear operand"))
            };
            let y = match step {
                Step::Input => unreachable!(),
                Step::Apply(j, op) => {
                    let out = op.run(read(*j)?, false)?;
                    if self.last_use[*j] == i {
                        values[*j] = None;
                    }
                    out
                }
                Step::Add(a, b) => {
                    let out = read(*a)?.add(read(*b)?)?;
                    if self.last_use[*a] == i {
                        values[*a] = None;
                    }
                    if self.last_use[*b] == i {
                        values[*b] = None;
                    }
                    out
                }
            };
            values.push(Some(y));
        }
        self.roots
            .iter()
            .zip(&self.outputs)
            .map(|(root, s)| match root {
                Some(i) => values[*i]
                    .clone()
                    .ok_or_else(|| invalid("missing linear output")),
                None => zeros(s),
            })
            .collect()
    }
    pub fn pull(&self, ys: Vec<Tensor>) -> Result<Vec<Tensor>> {
        let mut bars = vec![None; self.steps.len()];
        for (root, dy) in self.roots.iter().zip(ys) {
            if let Some(i) = root {
                accumulate(&mut bars[*i], dy)?;
            }
        }
        for i in (self.inputs.len()..self.steps.len()).rev() {
            let Some(bar) = bars[i].take() else { continue };
            match &self.steps[i] {
                Step::Input => unreachable!(),
                Step::Apply(src, op) => accumulate(&mut bars[*src], op.run(&bar, true)?)?,
                Step::Add(a, b) => {
                    accumulate(&mut bars[*a], bar.clone())?;
                    accumulate(&mut bars[*b], bar)?;
                }
            }
        }
        self.inputs
            .iter()
            .zip(bars)
            .map(|(s, x)| x.map_or_else(|| zeros(s), Ok))
            .collect()
    }
}

// A specialized linear kernel can run directly on a direction. For kernels
// without a dedicated adjoint, contract its columns with the cotangent one
// at a time. No numerical differencing or dense Jacobian is involved.
type Action = dyn Fn(&Tensor) -> Result<Tensor> + Send + Sync;
pub(super) struct Kernel {
    input: TensorSpec,
    forward: Box<Action>,
    adjoint: Option<Box<Action>>,
}
impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Kernel").field(&self.input).finish()
    }
}
impl Kernel {
    fn run(&self, x: &Tensor, transpose: bool) -> Result<Tensor> {
        if !transpose {
            return (self.forward)(x);
        }
        if let Some(pull) = &self.adjoint {
            return pull(x);
        }
        let s = &self.input;
        let n = s.shape.elem_count();
        if n == 0 || x.elem_count() == 0 {
            return zeros(s);
        }
        let unit = Tensor::ones(1, s.dtype, &s.device)?;
        let mut entries = Vec::with_capacity(n);
        for i in 0..n {
            let e = zero_pad(&unit, 0, i, n - i - 1)?.reshape(&s.shape)?;
            let col = (self.forward)(&e)?;
            entries.push(
                col.mul(x)?
                    .sum_all()?
                    .to_dtype(s.dtype)?
                    .to_device(&s.device)?,
            );
        }
        Tensor::stack(&entries.iter().collect::<Vec<_>>(), 0)?.reshape(&s.shape)
    }
}
impl Tangent {
    /// Record both actions of a linear map so pullback can avoid basis expansion.
    pub(super) fn paired(
        self,
        input: &Tensor,
        f: impl Fn(&Tensor, bool) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Result<Self> {
        match self {
            Self::Zero => Ok(Self::Zero),
            Self::Value(x) => f(&x, false).map(Self::Value),
            Self::Linear(_) => {
                let action = std::sync::Arc::new(f);
                let pull = action.clone();
                self.map(Op::Kernel(Kernel {
                    input: input.spec().clone(),
                    forward: Box::new(move |d| action(d, false)),
                    adjoint: Some(Box::new(move |g| pull(g, true))),
                }))
            }
        }
    }
    pub(super) fn through(
        self,
        input: &Tensor,
        f: impl Fn(&Tensor) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Result<Self> {
        match self {
            Self::Zero => Ok(Self::Zero),
            Self::Value(x) => f(&x).map(Self::Value),
            Self::Linear(_) => self.map(Op::Kernel(Kernel {
                input: input.spec().clone(),
                adjoint: None,
                forward: Box::new(f),
            })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_releases_a_shared_intermediate_only_after_its_last_use() -> Result<()> {
        let x = Tensor::full(2f64, (), &crate::Device::Cpu)?;
        let spec = x.spec().clone();
        let storage = Arc::new(Mutex::new(std::sync::Weak::new()));
        let track = storage.clone();
        let producer = Kernel {
            input: spec.clone(),
            adjoint: None,
            forward: Box::new(move |t| {
                let v = t.affine(2., 0.)?;
                *track.lock().expect("storage lock") = v.weak_storage();
                Ok(v)
            }),
        };
        let check = Kernel {
            input: spec.clone(),
            adjoint: None,
            forward: Box::new(move |t| {
                assert!(storage.lock().expect("storage lock").upgrade().is_none());
                Ok(t.clone())
            }),
        };
        let p = Program::new(
            vec![spec.clone()],
            vec![spec],
            vec![
                Step::Input,
                Step::Apply(0, Op::Kernel(producer)),
                Step::Apply(1, Op::Scale(3.)),
                Step::Add(1, 2),
                Step::Apply(3, Op::Kernel(check)),
            ],
            vec![Some(4)],
        );
        assert_eq!(p.push(vec![x])?[0].to_scalar::<f64>()?, 16.);
        Ok(())
    }
}
