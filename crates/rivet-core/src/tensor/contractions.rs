//! Label-based contractions lower to existing tensor views, reductions and GEMM.
use super::Tensor;
use crate::autograd::precision;
use crate::cpu_backend::contractions::feature_norm;
use crate::shape::checked_element_count;
use crate::{CpuStorage, Error, Layout, Result, Storage};
use std::collections::{BTreeMap, BTreeSet};

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

fn input(tensor: &Tensor) -> Result<(&CpuStorage, &Layout)> {
    let values = tensor.storage().cpu()?;
    Ok((values, tensor.layout()))
}

fn check_float(tensor: &Tensor, op: &'static str) -> Result<()> {
    if !tensor.dtype().is_float() {
        return Err(Error::UnsupportedDTypeForOp {
            op,
            dtype: tensor.dtype(),
        });
    }
    Ok(())
}

fn check_peer(a: &Tensor, b: &Tensor) -> Result<()> {
    if a.dtype() != b.dtype() {
        return Err(Error::DTypeMismatch {
            lhs: a.dtype(),
            rhs: b.dtype(),
        });
    }
    if !a.device().same_device(b.device()) {
        return Err(Error::DeviceMismatch);
    }
    Ok(())
}

impl Tensor {
    /// Contract ordered pairs of equally sized axes. The left free axes precede
    /// the right free axes, in their respective original orders.
    pub fn tensordot(&self, rhs: &Self, left: &[isize], right: &[isize]) -> Result<Self> {
        check_float(self, "tensordot")?;
        check_peer(self, rhs)?;
        if left.len() != right.len() {
            return Err(invalid("tensordot", "axis lists must have equal lengths"));
        }
        let a = self.normalize_axes(left)?;
        let b = rhs.normalize_axes(right)?;
        dot(self, rhs, &a, &b)
    }

    /// Contract the final `count` axes of self with the first `count` axes of rhs.
    pub fn tensordot_axes(&self, rhs: &Self, count: usize) -> Result<Self> {
        if count > self.rank().min(rhs.rank()) {
            return Err(invalid("tensordot", "axis count exceeds operand rank"));
        }
        let left: Vec<_> = (self.rank() - count..self.rank())
            .map(|d| d as isize)
            .collect();
        let right: Vec<_> = (0..count).map(|d| d as isize).collect();
        self.tensordot(rhs, &left, &right)
    }

    /// Einstein summation with ASCII labels, optional ellipses and explicit
    /// or implicit output. Repeated labels on one operand select its diagonal.
    pub fn einsum(equation: &str, operands: &[&Self]) -> Result<Self> {
        let first = *operands.first().ok_or(Error::EmptyTensorList)?;
        check_float(first, "einsum")?;
        for other in operands {
            check_peer(first, other)?;
        }
        einsum(equation, operands)
    }

    /// Normalize trailing features using population variance and optional
    /// affine parameters broadcastable to the feature shape.
    pub fn layer_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f64,
    ) -> Result<Self> {
        self.normalize_features(normalized_shape, weight, bias, eps, true)
    }

    /// Divide trailing features by sqrt(mean(x²) + eps), then apply weight.
    pub fn rms_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Self>,
        eps: f64,
    ) -> Result<Self> {
        self.normalize_features(normalized_shape, weight, None, eps, false)
    }

    fn normalize_features(
        &self,
        shape: &[usize],
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f64,
        center: bool,
    ) -> Result<Self> {
        if precision::promote(self)
            || weight.is_some_and(precision::promote)
            || bias.is_some_and(precision::promote)
        {
            let w = weight.map(precision::full).transpose()?;
            let b = bias.map(precision::full).transpose()?;
            return precision::full(self)?.normalize_features(
                shape,
                w.as_ref(),
                b.as_ref(),
                eps,
                center,
            );
        }
        let op = if center { "layer_norm" } else { "rms_norm" };
        check_float(self, op)?;
        if shape.is_empty() || !self.dims().ends_with(shape) || shape.contains(&0) {
            return Err(invalid(
                op,
                "normalized_shape must match a nonempty trailing feature shape",
            ));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(invalid(op, "eps must be finite and positive"));
        }
        // These are private kernel views. Record the original parameter
        // positions once, with the broadcast reductions in the fused VJP.
        let parameter = |p: &Self| {
            check_peer(self, p)?;
            let layout = p
                .layout()
                .broadcast_as(shape)?
                .broadcast_as(self.shape().clone())?;
            p.with_shared_storage(layout)
        };
        let expanded_weight = weight.map(parameter).transpose()?;
        let expanded_bias = bias.map(parameter).transpose()?;
        // An empty batch can have enormous inactive feature dimensions.
        let width = if self.elem_count() == 0 {
            1
        } else {
            checked_element_count(shape)?
        };
        if self.device().is_cuda() {
            let dtype = self.dtype();
            let rows = self
                .to_dtype(crate::DType::F64)?
                .reshape([self.elem_count() / width, width])?;
            let values = if center {
                let shifted = rows.broadcast_sub(&rows.narrow(1, 0, 1)?)?;
                shifted.broadcast_sub(&shifted.mean_keepdim(1)?)?
            } else {
                rows
            };
            let inv = values.square()?.mean_keepdim(1)?.add_scalar(eps)?.rsqrt()?;
            let mut output = values.broadcast_mul(&inv)?.reshape(self.shape())?;
            if let Some(w) = weight {
                output = output.broadcast_mul(&w.to_dtype(crate::DType::F64)?)?;
            }
            if let Some(b) = bias {
                output = output.broadcast_add(&b.to_dtype(crate::DType::F64)?)?;
            }
            return output.to_dtype(dtype);
        }
        let output = if self.elem_count() == 0 {
            Self::zeros(self.shape(), self.dtype(), self.device())?
        } else {
            let storage = feature_norm(
                input(self)?,
                width,
                expanded_weight.as_ref().map(input).transpose()?,
                expanded_bias.as_ref().map(input).transpose()?,
                eps,
                center,
            )?;
            Self::from_exact_owned_storage(Storage::Cpu(storage), self.shape().clone())?
        };
        let output = output.record_optional([Some(self), weight, bias], || {
            use crate::autograd::{NormRule, VjpRule};
            Ok(VjpRule::Norm(NormRule::save(
                self, weight, bias, width, eps, center,
            )?))
        })?;
        Ok(output)
    }
}

// One contraction planner for eager tensors and traced expressions. Only
// the leaf operations and the empty-product edge depend on the interpreter.
pub(crate) trait Operand: Clone {
    fn alias(&self) -> Self;
    fn dims(&self) -> &[usize];
    fn rank(&self) -> usize {
        self.dims().len()
    }
    fn diagonal(&self, offset: isize, i: usize, j: usize) -> Result<Self>;
    fn sum_dims(&self, axes: &[isize], keep: bool) -> Result<Self>;
    fn permute(&self, axes: &[usize]) -> Result<Self>;
    fn unsqueeze(&self, axis: usize) -> Result<Self>;
    fn broadcast_mul(&self, rhs: &Self) -> Result<Self>;
    fn broadcast_as(&self, shape: &[usize]) -> Result<Self>;
    fn reshape(&self, shape: Vec<usize>) -> Result<Self>;
    fn view(&self, shape: Vec<usize>) -> Result<Self>;
    fn matmul(&self, rhs: &Self) -> Result<Self>;
    fn broadcast_matmul(&self, rhs: &Self) -> Result<Self>;
    fn empty_product(&self, rhs: &Self, out: Vec<usize>) -> Result<Self>;
}

impl Operand for Tensor {
    fn alias(&self) -> Self {
        self.untracked_alias()
    }
    fn dims(&self) -> &[usize] {
        self.dims()
    }
    fn diagonal(&self, offset: isize, i: usize, j: usize) -> Result<Self> {
        self.diagonal(offset, i, j)
    }
    fn sum_dims(&self, axes: &[isize], keep: bool) -> Result<Self> {
        self.sum_dims(axes, keep)
    }
    fn permute(&self, axes: &[usize]) -> Result<Self> {
        self.permute(axes)
    }
    fn unsqueeze(&self, axis: usize) -> Result<Self> {
        self.unsqueeze(axis)
    }
    fn broadcast_mul(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_mul(rhs)
    }
    fn broadcast_as(&self, shape: &[usize]) -> Result<Self> {
        self.broadcast_as(shape)
    }
    fn reshape(&self, shape: Vec<usize>) -> Result<Self> {
        self.reshape(shape)
    }
    fn view(&self, shape: Vec<usize>) -> Result<Self> {
        self.view(shape)
    }
    fn matmul(&self, rhs: &Self) -> Result<Self> {
        self.matmul(rhs)
    }
    fn broadcast_matmul(&self, rhs: &Self) -> Result<Self> {
        self.broadcast_matmul(rhs)
    }
    fn empty_product(&self, right: &Self, out: Vec<usize>) -> Result<Self> {
        let tensor = Tensor::zeros(out, self.dtype(), self.device())?;
        // An empty contracted axis can still yield a nonempty output.
        // Preserve both edges without creating enormous broadcast views.
        let tensor = tensor.record([self, right], || {
            use crate::autograd::{ShapeRule, VjpRule};
            Ok(VjpRule::Shape(ShapeRule::EmptyProduct(Box::new([
                self.shape().clone(),
                right.shape().clone(),
            ]))))
        })?;
        Ok(tensor)
    }
}

pub(crate) fn einsum<T: Operand>(equation: &str, operands: &[&T]) -> Result<T> {
    let (terms, output) = parse(equation, operands)?;
    let mut remaining = BTreeMap::new();
    for term in &terms {
        for label in &term.labels {
            *remaining.entry(*label).or_insert(0usize) += 1;
        }
    }
    // Reduce axes as soon as their last use has been reached. Singleton
    // terms such as "ii->i" remain zero-copy through the final reorder.
    let mut current: Option<Term<T>> = None;
    for term in terms {
        for label in &term.labels {
            *remaining.get_mut(label).expect("input label counted") -= 1;
        }
        let keep: BTreeSet<_> = output
            .iter()
            .copied()
            .chain(remaining.iter().filter_map(|(&k, &v)| (v > 0).then_some(k)))
            .collect();
        current = Some(match current {
            None => term.sum_unused(&keep)?,
            Some(lhs) => {
                let mut required = keep.clone();
                required.extend(&lhs.labels);
                lhs.contract(term.sum_unused(&required)?, &keep)?
            }
        });
    }
    current.ok_or(Error::EmptyTensorList)?.reorder(&output)
}

pub(crate) fn dot<T: Operand>(a: &T, b: &T, left: &[usize], right: &[usize]) -> Result<T> {
    let mut labels: Vec<_> = (a.rank()..a.rank() + b.rank()).collect();
    for (&i, &j) in left.iter().zip(right) {
        if a.dims()[i] != b.dims()[j] {
            return Err(invalid(
                "tensordot",
                "contracted dimensions must have equal lengths",
            ));
        }
        labels[j] = i;
    }
    let lhs = Term {
        tensor: a.clone(),
        labels: (0..a.rank()).collect(),
    };
    let rhs = Term {
        tensor: b.clone(),
        labels,
    };
    Ok(lhs.contract(rhs, &BTreeSet::new())?.tensor)
}

struct Term<T> {
    tensor: T,
    labels: Vec<usize>,
}

impl<T: Operand> Term<T> {
    fn diagonalize(mut self) -> Result<Self> {
        let mut i = 0;
        while i < self.labels.len() {
            let label = self.labels[i];
            if let Some(j) = self.labels[..i].iter().position(|&x| x == label) {
                if self.tensor.dims()[i] != self.tensor.dims()[j] {
                    return Err(invalid("einsum", "repeated labels must have equal lengths"));
                }
                self.tensor = self.tensor.diagonal(0, j, i)?;
                self.labels.remove(i);
                self.labels.remove(j);
                self.labels.push(label);
                i -= 1;
            } else {
                i += 1;
            }
        }
        Ok(self)
    }

    fn sum_unused(mut self, keep: &BTreeSet<usize>) -> Result<Self> {
        let axes: Vec<_> = self
            .labels
            .iter()
            .enumerate()
            .filter_map(|(i, k)| (!keep.contains(k)).then_some(i as isize))
            .collect();
        if !axes.is_empty() {
            self.tensor = self.tensor.sum_dims(&axes, false)?;
            self.labels.retain(|k| keep.contains(k));
        }
        Ok(self)
    }

    fn axis(&self, label: usize) -> usize {
        self.labels
            .iter()
            .position(|&k| k == label)
            .expect("known label")
    }

    fn reorder(&self, order: &[usize]) -> Result<T> {
        if self.labels == order {
            return Ok(self.tensor.clone());
        }
        let perm: Vec<_> = order.iter().map(|&k| self.axis(k)).collect();
        self.tensor.permute(&perm)
    }

    fn contract(self, rhs: Self, keep: &BTreeSet<usize>) -> Result<Self> {
        let mut batch = Vec::new();
        let mut rows = Vec::new();
        let mut inner = Vec::new();
        for &label in &self.labels {
            if !rhs.labels.contains(&label) {
                rows.push(label);
            } else if keep.contains(&label) {
                batch.push(label);
            } else {
                inner.push(label);
            }
        }
        let cols: Vec<_> = rhs
            .labels
            .iter()
            .copied()
            .filter(|k| !self.labels.contains(k))
            .collect();
        let labels = [batch.as_slice(), &rows, &cols].concat();
        let mut left = self.reorder(&[batch.as_slice(), &rows, &inner].concat())?;
        let mut right = rhs.reorder(&[batch.as_slice(), &inner, &cols].concat())?;
        let rank = batch.len();
        if inner.is_empty() {
            // Outer products and elementwise products need no GEMM packing.
            for _ in &cols {
                left = left.unsqueeze(left.rank())?;
            }
            for _ in &rows {
                right = right.unsqueeze(rank)?;
            }
            return Ok(Self {
                tensor: left.broadcast_mul(&right)?,
                labels,
            });
        }
        let mut out = Vec::with_capacity(labels.len());
        let common = |x: usize, y: usize| if x == 1 { y } else { x };
        for i in 0..rank {
            out.push(common(left.dims()[i], right.dims()[i]));
        }
        let row_end = rank + rows.len();
        let k_end = rank + inner.len();
        out.extend_from_slice(&left.dims()[rank..row_end]);
        out.extend_from_slice(&right.dims()[k_end..]);
        let mut a = left.dims().to_vec();
        let mut b = right.dims().to_vec();
        for i in 0..inner.len() {
            let size = common(a[row_end + i], b[rank + i]);
            a[row_end + i] = size;
            b[rank + i] = size;
        }
        if out.contains(&0) || a[row_end..].contains(&0) {
            let tensor = left.empty_product(&right, out)?;
            return Ok(Self { tensor, labels });
        }
        let m = checked_element_count(&a[rank..row_end])?;
        let k = checked_element_count(&a[row_end..])?;
        let n = checked_element_count(&b[k_end..])?;
        if left.dims() != a {
            left = left.broadcast_as(&a[..])?;
        }
        if right.dims() != b {
            right = right.broadcast_as(&b[..])?;
        }
        a.truncate(rank);
        a.extend([m, k]);
        b.truncate(rank);
        b.extend([k, n]);
        let lhs = left.reshape(a)?;
        let rhs = right.reshape(b)?;
        let product = if rank == 0 {
            lhs.matmul(&rhs)?
        } else {
            lhs.broadcast_matmul(&rhs)?
        };
        Ok(Self {
            tensor: product.view(out)?,
            labels,
        })
    }
}

// ASCII labels use their byte codes. Ellipsis axes get distinct, right-aligned
// identifiers beyond ASCII so a rank-zero ellipsis contributes no dimensions.
const ELLIPSIS: usize = 128;
fn labels(spec: &str, rank: Option<usize>, ellipsis: usize) -> Result<Vec<usize>> {
    let (prefix, suffix) = spec.split_once("...").unwrap_or((spec, ""));
    if !prefix
        .bytes()
        .chain(suffix.bytes())
        .all(|c| c.is_ascii_alphabetic())
    {
        return Err(invalid(
            "einsum",
            "only ASCII letters and one ellipsis per term are allowed",
        ));
    }
    let named = prefix.len() + suffix.len();
    let width = match rank {
        Some(n) if n < named || (n > named && !spec.contains("...")) => {
            return Err(invalid(
                "einsum",
                "input labels do not match the operand rank",
            ));
        }
        Some(n) => n - named,
        None if spec.contains("...") => ellipsis,
        None => 0,
    };
    Ok(prefix
        .bytes()
        .map(usize::from)
        .chain(ELLIPSIS + ellipsis - width..ELLIPSIS + ellipsis)
        .chain(suffix.bytes().map(usize::from))
        .collect())
}

fn parse<T: Operand>(equation: &str, operands: &[&T]) -> Result<(Vec<Term<T>>, Vec<usize>)> {
    let eq: String = equation
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let (input, explicit) = eq
        .split_once("->")
        .map_or((eq.as_str(), None), |(a, b)| (a, Some(b)));
    let pieces: Vec<_> = input.split(',').collect();
    if pieces.len() != operands.len() {
        return Err(invalid("einsum", "expected one subscript per operand"));
    }
    let ellipsis = pieces
        .iter()
        .zip(operands)
        .map(|(p, t)| {
            t.rank()
                .saturating_sub(p.bytes().filter(u8::is_ascii_alphabetic).count())
        })
        .max()
        .unwrap_or(0);
    let mut sizes = BTreeMap::new();
    let mut counts = BTreeMap::new();
    let mut terms = Vec::with_capacity(operands.len());
    for (piece, &tensor) in pieces.into_iter().zip(operands) {
        let labels = labels(piece, Some(tensor.rank()), ellipsis)?;
        for (&label, &size) in labels.iter().zip(tensor.dims()) {
            *counts.entry(label).or_insert(0usize) += 1;
            let previous = sizes.entry(label).or_insert(1);
            if *previous == 1 {
                *previous = size;
            } else if size != 1 && size != *previous {
                return Err(invalid(
                    "einsum",
                    "incompatible dimensions for a shared label",
                ));
            }
        }
        terms.push(
            Term {
                tensor: tensor.alias(),
                labels,
            }
            .diagonalize()?,
        );
    }
    let output = if let Some(spec) = explicit {
        let labels = labels(spec, None, ellipsis)?;
        let mut used = BTreeSet::new();
        for &label in &labels {
            if !counts.contains_key(&label) || !used.insert(label) {
                return Err(invalid(
                    "einsum",
                    "output labels must be unique and present in an input",
                ));
            }
        }
        labels
    } else {
        (ELLIPSIS..ELLIPSIS + ellipsis)
            .chain(
                counts
                    .iter()
                    .filter_map(|(&k, &count)| (k < ELLIPSIS && count == 1).then_some(k)),
            )
            .collect()
    };
    Ok((terms, output))
}
