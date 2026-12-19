//! Label-based contractions lower to existing tensor views, reductions and GEMM.
use crate::tensor::Tensor;
use crate::tensor::checked_element_count;
use crate::tensor::ops::Eager;
use crate::tensor::ops::internal_kernel::feature_norm;
use crate::{Error, Result};
use crate::{bind, primitives};
use std::collections::{BTreeMap, BTreeSet};

crate::tensor::ops::define_ops! { Contractions;
    189: Tensordot => Tensor::tensordot, Kernel, Fixed(2) -> Tensor [left, right] => contraction, Structured jvp(Bilinear) ir(Tensordot "rivet.tensordot") lowering(StableHlo, cpu);
    190: Einsum => Tensor::einsum, Composite, Variadic(1) -> Tensor [equation] => contraction, NoKernel jvp(Custom) jet(Composite) ir(Equation "rivet.einsum") lowering(Decomposition shared(float) => structured);
    191: LayerNorm => Tensor::layer_norm, Kernel, Range(1, 3) -> Tensor [normalized_shape, eps] => contraction, Structured jvp(Custom) jet(Recurrence) ir(LayerNorm "rivet.layer_norm") lowering(Decomposition, cpu);
    192: RmsNorm => Tensor::rms_norm, Kernel, Range(1, 2) -> Tensor [normalized_shape, eps] => contraction, Structured jvp(Custom) jet(Recurrence) ir(FeatureNorm "rivet.rms_norm") lowering(Decomposition, cpu);
    321: TensordotAxes => Tensor::tensordot_axes, Composite, Fixed(2) -> Tensor [count] => contraction, NoKernel jvp(Bilinear) ir(Count "rivet.tensordot_axes") lowering(StableHlo, cpu);
}

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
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
        bind(primitives::Tensordot, [self, rhs], (left, right))
    }

    /// Contract the final `count` axes of self with the first `count` axes of rhs.
    pub fn tensordot_axes(&self, rhs: &Self, count: usize) -> Result<Self> {
        bind(primitives::TensordotAxes, [self, rhs], count)
    }

    /// Einstein summation with ASCII labels, optional ellipses and explicit
    /// or implicit output. Repeated labels on one operand select its diagonal.
    pub fn einsum(equation: &str, operands: &[&Self]) -> Result<Self> {
        bind(primitives::Einsum, operands, equation)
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
        bind(
            primitives::LayerNorm,
            (self, weight, bias),
            (normalized_shape, eps),
        )
    }

    /// Divide trailing features by sqrt(mean(x²) + eps), then apply weight.
    pub fn rms_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Self>,
        eps: f64,
    ) -> Result<Self> {
        bind(primitives::RmsNorm, (self, weight), (normalized_shape, eps))
    }

    fn normalize_features(
        &self,
        shape: &[usize],
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f64,
        center: bool,
    ) -> Result<Self> {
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
        let parameter = |p: &Self| {
            check_peer(self, p)?;
            p.broadcast_as(shape)?.broadcast_as(self.shape())
        };
        let weight = weight.map(parameter).transpose()?;
        let bias = bias.map(parameter).transpose()?;
        if self.elem_count() == 0 {
            return self.force_contiguous();
        }
        feature_norm(
            self,
            checked_element_count(shape)?,
            weight.as_ref(),
            bias.as_ref(),
            eps,
            center,
        )
    }
}

struct Term {
    tensor: Tensor,
    labels: Vec<usize>,
}

impl Term {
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

    fn reorder(&self, order: &[usize]) -> Result<Tensor> {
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
            return Ok(Self {
                tensor: Tensor::zeros(out, left.dtype(), left.device())?,
                labels,
            });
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

fn parse(equation: &str, operands: &[&Tensor]) -> Result<(Vec<Term>, Vec<usize>)> {
    let mut terms = Vec::with_capacity(operands.len());
    let (output, _) = parse_labels(
        equation,
        operands,
        |x| x.dims(),
        |tensor, labels| {
            check_peer(operands[0], tensor)?;
            terms.push(
                Term {
                    tensor: (*tensor).clone(),
                    labels,
                }
                .diagonalize()?,
            );
            Ok(())
        },
    )?;
    Ok((terms, output))
}

/// Single-operand permutations and diagonals need no arithmetic or allocation.
pub(crate) fn einsum_view(x: &Tensor, equation: &str) -> Result<Option<Tensor>> {
    check_float(x, "einsum")?;
    let (mut terms, output) = parse(equation, &[x])?;
    let term = terms.pop().ok_or(Error::EmptyTensorList)?;
    if term.labels.len() == output.len() {
        return term.reorder(&output).map(Some);
    }
    Ok(None)
}

pub(super) fn einsum_shape(equation: &str, shapes: &[&[usize]]) -> Result<Vec<usize>> {
    let (output, sizes) = parse_labels(
        equation,
        shapes,
        |x| *x,
        |s, labels| {
            for (i, label) in labels.iter().enumerate() {
                if let Some(j) = labels[..i].iter().position(|k| k == label)
                    && s[i] != s[j]
                {
                    return Err(invalid("einsum", "repeated labels must have equal lengths"));
                }
            }
            Ok(())
        },
    )?;
    Ok(output.iter().map(|k| sizes[k]).collect())
}

pub(crate) fn parse_labels<T>(
    equation: &str,
    operands: &[T],
    shape: impl Fn(&T) -> &[usize],
    mut visit: impl FnMut(&T, Vec<usize>) -> Result<()>,
) -> Result<(Vec<usize>, BTreeMap<usize, usize>)> {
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
            shape(t)
                .len()
                .saturating_sub(p.bytes().filter(u8::is_ascii_alphabetic).count())
        })
        .max()
        .unwrap_or(0);
    let mut sizes = BTreeMap::new();
    let mut counts = BTreeMap::new();
    for (piece, tensor) in pieces.into_iter().zip(operands) {
        let labels = labels(piece, Some(shape(tensor).len()), ellipsis)?;
        for (&label, &size) in labels.iter().zip(shape(tensor)) {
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
        visit(tensor, labels)?;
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
    Ok((output, sizes))
}

impl Eager<[&Tensor; 2], (&[isize], &[isize])> for primitives::Tensordot {
    type Output = Tensor;

    fn eager(
        self,
        [this, rhs]: [&Tensor; 2],
        (left, right): (&[isize], &[isize]),
    ) -> Result<Self::Output> {
        check_float(this, "tensordot")?;
        check_peer(this, rhs)?;
        if left.len() != right.len() {
            return Err(invalid("tensordot", "axis lists must have equal lengths"));
        }
        let a = this.normalize_axes(left)?;
        let b = rhs.normalize_axes(right)?;
        let mut labels: Vec<_> = (this.rank()..this.rank() + rhs.rank()).collect();
        for (&i, &j) in a.iter().zip(&b) {
            if this.dims()[i] != rhs.dims()[j] {
                return Err(invalid(
                    "tensordot",
                    "contracted dimensions must have equal lengths",
                ));
            }
            labels[j] = i;
        }
        let lhs = Term {
            tensor: this.clone(),
            labels: (0..this.rank()).collect(),
        };
        let rhs = Term {
            tensor: rhs.clone(),
            labels,
        };
        Ok(lhs.contract(rhs, &BTreeSet::new())?.tensor)
    }
}

impl Eager<[&Tensor; 2], usize> for primitives::TensordotAxes {
    type Output = Tensor;

    fn eager(self, [this, rhs]: [&Tensor; 2], count: usize) -> Result<Self::Output> {
        if count > this.rank().min(rhs.rank()) {
            return Err(invalid("tensordot", "axis count exceeds operand rank"));
        }
        let left: Vec<_> = (this.rank() - count..this.rank())
            .map(|d| d as isize)
            .collect();
        let right: Vec<_> = (0..count).map(|d| d as isize).collect();
        this.tensordot(rhs, &left, &right)
    }
}

impl Eager<&[&Tensor], &str> for primitives::Einsum {
    type Output = Tensor;

    fn eager(self, operands: &[&Tensor], equation: &str) -> Result<Self::Output> {
        let first = *operands.first().ok_or(Error::EmptyTensorList)?;
        check_float(first, "einsum")?;
        let (terms, output) = parse(equation, operands)?;
        let mut remaining = BTreeMap::new();
        for term in &terms {
            for label in &term.labels {
                *remaining.entry(*label).or_insert(0usize) += 1;
            }
        }
        // Reduce axes as soon as their last use has been reached. Singleton
        // terms such as "ii->i" remain zero-copy through the final reorder.
        let mut current: Option<Term> = None;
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
}

impl Eager<(&Tensor, Option<&Tensor>, Option<&Tensor>), (&[usize], f64)> for primitives::LayerNorm {
    type Output = Tensor;

    fn eager(
        self,
        (this, weight, bias): (&Tensor, Option<&Tensor>, Option<&Tensor>),
        (normalized_shape, eps): (&[usize], f64),
    ) -> Result<Self::Output> {
        this.normalize_features(normalized_shape, weight, bias, eps, true)
    }
}

impl Eager<(&Tensor, Option<&Tensor>), (&[usize], f64)> for primitives::RmsNorm {
    type Output = Tensor;

    fn eager(
        self,
        (this, weight): (&Tensor, Option<&Tensor>),
        (normalized_shape, eps): (&[usize], f64),
    ) -> Result<Self::Output> {
        this.normalize_features(normalized_shape, weight, None, eps, false)
    }
}
