//! Shape and dtype rules. No storage access or tensor data allocation.
use super::{InferOptions, OpId, OpOutput, OutputSpec, Primitive};
use crate::{
    DType, Device, Error, InferredTensor, Layout, Result, Shape, TensorSpec, tensor::axis::resolve,
};
use OpId::*;

mod lapack;
mod math;
mod matrix;
mod spatial;
mod views;
pub(crate) use lapack::*;
pub(crate) use math::*;
pub(crate) use matrix::*;
pub(crate) use spatial::*;
pub(crate) use views::*;

pub(crate) type InferFn = fn(&Context<'_>) -> Result<Vec<InferredTensor>>;
pub(crate) struct Context<'a> {
    id: OpId,
    xs: &'a [TensorSpec],
    p: &'a InferOptions,
    device: Device,
    check_backend: bool,
}

impl OpId {
    pub fn infer(self, inputs: &[TensorSpec], options: &InferOptions) -> Result<OutputSpec> {
        self.primitive().infer(inputs, options)
    }
}

impl Primitive {
    pub fn infer(&self, inputs: &[TensorSpec], options: &InferOptions) -> Result<OutputSpec> {
        self.id.primitive().infer_registered(inputs, options)
    }

    /// Evaluate shape, dtype and device rules without checking kernel availability.
    pub fn abstract_eval(
        &self,
        inputs: &[TensorSpec],
        options: &InferOptions,
    ) -> Result<OutputSpec> {
        self.id.primitive().evaluate(inputs, options, false)
    }

    // Only call this with a canonical declaration, never a caller-modified copy.
    #[inline]
    pub(super) fn infer_registered(
        &self,
        inputs: &[TensorSpec],
        options: &InferOptions,
    ) -> Result<OutputSpec> {
        self.evaluate(inputs, options, true)
    }

    fn evaluate(
        &self,
        inputs: &[TensorSpec],
        options: &InferOptions,
        check_backend: bool,
    ) -> Result<OutputSpec> {
        let def = self;
        let c = Context {
            check_backend,
            id: self.id,
            xs: inputs,
            p: options,
            device: inputs
                .first()
                .map(|x| &x.device)
                .or(options.device.as_ref())
                .cloned()
                .unwrap_or_default(),
        };
        c.require(
            def.schema.inputs.accepts(inputs.len()),
            "wrong number of tensor operands",
        )?;
        for x in inputs {
            x.shape.checked_elem_count()?;
            if x.device != c.device {
                return Err(Error::DeviceMismatch);
            }
        }
        if let Some(x) = inputs.first() {
            c.supports(x.dtype)?;
        }
        let mut tensors = (def.infer_fn)(&c)?;
        if matches!(self.id, ToDevice | CopyTo | CopyManyTo)
            && let Some(device) = &options.device
        {
            for t in &mut tensors {
                if check_backend {
                    check_dtype(self.id, t.dtype, device.supported_dtypes(self.id))?;
                }
                t.device = device.clone();
            }
        }
        debug_assert!(match def.schema.output {
            OpOutput::Tensor | OpOutput::Iterator => tensors.len() == 1,
            OpOutput::Pair => tensors.len() == 2,
            OpOutput::Triple => tensors.len() == 3,
            OpOutput::List => true,
            OpOutput::Bool | OpOutput::Unit | OpOutput::Index => tensors.is_empty(),
        });
        for t in &tensors {
            if t.shape.iter().all(Option::is_some) && !t.shape.contains(&Some(0)) {
                t.shape.iter().flatten().copied().try_fold(1, mul)?;
            }
        }
        let iterator_len = if def.schema.output == OpOutput::Iterator {
            Some(c.x().dims()[c.axis()?])
        } else {
            None
        };
        Ok(OutputSpec {
            output: def.schema.output,
            tensors,
            iterator_len,
        })
    }
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::ShapeElementCountOverflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::ShapeElementCountOverflow)
}
use crate::tensor::axis::resolve_axes as axes;
pub(super) fn same_dtype(a: DType, b: DType) -> Result<()> {
    if a != b {
        return Err(Error::DTypeMismatch { lhs: a, rhs: b });
    }
    Ok(())
}
pub(super) fn require_mask(actual: DType) -> Result<()> {
    if actual != DType::U8 {
        return Err(Error::UnexpectedDType {
            expected: DType::U8,
            actual,
        });
    }
    Ok(())
}
pub(super) fn same_shape(a: &[usize], b: &[usize]) -> Result<()> {
    if a != b {
        return Err(Error::ShapeMismatchBinary {
            lhs: a.to_vec(),
            rhs: b.to_vec(),
        });
    }
    Ok(())
}
#[inline]
pub(crate) fn check_dtype(id: OpId, dtype: DType, supported: &[DType]) -> Result<()> {
    if supported.is_empty() {
        return Err(Error::UnsupportedBackendOperation { op: id.name() });
    }
    if supported.contains(&dtype) {
        return Ok(());
    }
    Err(unsupported_dtype(id, dtype))
}

fn unsupported_dtype(id: OpId, dtype: DType) -> Error {
    if id == Matmul {
        Error::UnsupportedMatmulDType { dtype }
    } else {
        Error::UnsupportedDTypeForOp {
            op: id.name(),
            dtype,
        }
    }
}

impl Context<'_> {
    fn x(&self) -> &TensorSpec {
        &self.xs[0]
    }
    fn err(&self, reason: &'static str) -> Error {
        Error::InvalidArgument {
            op: self.id.name(),
            reason,
        }
    }
    fn require(&self, ok: bool, msg: &'static str) -> Result<()> {
        if ok { Ok(()) } else { Err(self.err(msg)) }
    }
    fn supports(&self, dtype: DType) -> Result<()> {
        if !self.check_backend {
            return Ok(());
        }
        check_dtype(self.id, dtype, self.device.supported_dtypes(self.id))
    }
    fn dtype(&self) -> Result<DType> {
        self.p.dtype.ok_or(self.err("expected dtype"))
    }
    fn n(&self) -> Result<usize> {
        self.p.n.ok_or(self.err("expected a length"))
    }
    fn size(&self) -> Result<usize> {
        match self.p.size.as_slice() {
            [s] => Ok(*s),
            _ => Err(self.err("expected one size")),
        }
    }
    fn dim(&self) -> Result<isize> {
        self.p.dim.ok_or(self.err("expected dim"))
    }
    fn axis(&self) -> Result<usize> {
        resolve(self.dim()?, self.x().shape.rank())
    }
    fn dims(&self) -> Result<&[isize]> {
        self.p.dims.as_deref().ok_or(self.err("expected dims"))
    }
    fn shape(&self) -> Result<&[i128]> {
        self.p.shape.as_deref().ok_or(self.err("expected shape"))
    }
    fn sizes(&self) -> Result<Vec<usize>> {
        self.shape()?
            .iter()
            .map(|&n| usize::try_from(n).map_err(|_| self.err("invalid shape")))
            .collect()
    }
    fn uniform(&self) -> Result<()> {
        for x in &self.xs[1..] {
            same_dtype(self.x().dtype, x.dtype)?;
        }
        Ok(())
    }
    fn broadcast(&self) -> Result<Shape> {
        self.xs[1..]
            .iter()
            .try_fold(self.x().shape.clone(), |s, x| {
                s.broadcast_shape_binary_op(&x.shape)
            })
    }
    fn dynamic(&self, shape: Vec<Option<usize>>, dtype: DType) -> InferredTensor {
        InferredTensor {
            shape,
            dtype,
            device: self.device.clone(),
        }
    }
    fn tensor(&self, shape: &[usize], dtype: DType) -> InferredTensor {
        self.dynamic(shape.iter().copied().map(Some).collect(), dtype)
    }
    fn one(&self, shape: &[usize], dtype: DType) -> Result<Vec<InferredTensor>> {
        Ok(vec![self.tensor(shape, dtype)])
    }
    fn like(&self, shape: &[usize]) -> Result<Vec<InferredTensor>> {
        self.one(shape, self.x().dtype)
    }
}

pub(crate) fn preserve(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    match c.id {
        SliceAssign | SliceFill => {
            let target = Layout::contiguous(&c.x().shape)
                .as_ref()
                .slice_plan(&c.p.indices)?
                .0;
            if c.id == SliceAssign {
                Layout::contiguous(&c.xs[1].shape)
                    .as_ref()
                    .broadcast_as(target.shape())?;
            }
        }
        SliceScatter | SliceScatter0 => {
            let i = if c.id == SliceScatter0 {
                resolve(0, c.x().shape.rank())?
            } else {
                c.axis()?
            };
            let src = c.xs[1].dims();
            c.require(src.len() == c.x().shape.rank(), "invalid source rank")?;
            let target = Layout::contiguous(&c.x().shape)
                .as_ref()
                .narrow(i, c.p.start, src[i])?;
            same_shape(target.dims(), src)?;
        }
        Flip => {
            // Reversing an axis twice cancels the first reversal.
            for &dim in c.dims()? {
                resolve(dim, c.x().shape.rank())?;
            }
        }
        RollDims => {
            axes(c.dims()?, c.x().shape.rank())?;
        }
        Roll | Softmax | LogSoftmax | Normalize => {
            c.axis()?;
        }
        _ => (),
    }
    c.like(c.x().dims())
}
fn strict_inputs(a: &Shape, b: &Shape, lhs: DType, rhs: DType) -> Result<()> {
    same_shape(a.dims(), b.dims())?;
    same_dtype(lhs, rhs)
}

fn predicate_shape(a: &Shape, b: &Shape, lhs: DType, rhs: DType) -> Result<Shape> {
    same_dtype(lhs, rhs)?;
    if a == b {
        Ok(a.clone())
    } else {
        a.broadcast_shape_binary_op(b)
    }
}

pub(crate) fn strict(c: &Context) -> Result<Vec<InferredTensor>> {
    let (x, y) = (c.x(), &c.xs[1]);
    strict_inputs(&x.shape, &y.shape, x.dtype, y.dtype)?;
    c.like(x.dims())
}

/// Borrowed forms of the registered rules used on the fixed-arity path.
/// The executor verifies the schema before entering these functions.
pub(crate) mod fixed {
    use super::*;
    use crate::Tensor;
    pub(crate) fn preserve(xs: &[&Tensor]) -> Result<(Shape, DType)> {
        Ok((xs[0].shape().clone(), xs[0].dtype()))
    }
    pub(crate) fn strict(xs: &[&Tensor]) -> Result<(Shape, DType)> {
        let (x, y) = (xs[0], xs[1]);
        strict_inputs(x.shape(), y.shape(), x.dtype(), y.dtype())?;
        if !x.device().same_device(y.device()) {
            return Err(Error::DeviceMismatch);
        }
        preserve(xs)
    }
    pub(crate) fn broadcast(xs: &[&Tensor]) -> Result<(Shape, DType)> {
        let (x, y) = (xs[0], xs[1]);
        if !x.device().same_device(y.device()) {
            return Err(Error::DeviceMismatch);
        }
        Ok((
            predicate_shape(x.shape(), y.shape(), x.dtype(), y.dtype())?,
            x.dtype(),
        ))
    }
    pub(crate) fn predicate(xs: &[&Tensor]) -> Result<(Shape, DType)> {
        let shape = if xs.len() == 1 {
            xs[0].shape().clone()
        } else {
            broadcast(xs)?.0
        };
        Ok((shape, DType::U8))
    }
}

pub(crate) fn broadcast(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    c.like(c.broadcast()?.dims())
}
pub(crate) fn predicate(c: &Context) -> Result<Vec<InferredTensor>> {
    let shape = match c.xs {
        [x] => x.shape.clone(),
        [x, y] => predicate_shape(&x.shape, &y.shape, x.dtype, y.dtype)?,
        _ => return Err(c.err("invalid predicate arity")),
    };
    if c.id == AllClose {
        return Ok(vec![]);
    }
    c.one(shape.dims(), DType::U8)
}
pub(crate) fn no_tensor(c: &Context) -> Result<Vec<InferredTensor>> {
    c.uniform()?;
    if c.xs.len() == 2 {
        same_shape(c.x().dims(), c.xs[1].dims())?;
    }
    Ok(vec![])
}

pub(crate) fn factory(c: &Context) -> Result<Vec<InferredTensor>> {
    let dtype = match c.id {
        TrilMask | TriuMask => DType::U8,
        RandPerm => DType::I64,
        _ => c.dtype()?,
    };
    c.supports(dtype)?;
    let shape = match c.id {
        Arange | ArangeStep if c.p.range.is_some() => {
            let (start, end, step) = c.p.range.ok_or(c.err("expected range"))?;
            c.require(
                dtype.is_int() && (c.id == ArangeStep || step == 1),
                "expected integer range with valid step",
            )?;
            let n = <i64 as crate::RangeElement>::range_len(start, end, step)?
                .ok_or(Error::RangeOverflow)?;
            vec![n]
        }
        Arange | ArangeStep if c.p.n.is_none() => return Ok(vec![c.dynamic(vec![None], dtype)]),
        Arange | ArangeStep | RandPerm | Linspace | Logspace => vec![c.n()?],
        Eye => {
            c.require(c.p.size.len() == 2, "expected rows and columns")?;
            c.p.size.clone()
        }
        _ => c.sizes()?,
    };
    c.one(&shape, dtype)
}

pub(super) fn where_shape(
    mask: &Shape,
    mask_dtype: DType,
    a: (&Shape, DType),
    b: (&Shape, DType),
) -> Result<Shape> {
    require_mask(mask_dtype)?;
    same_dtype(a.1, b.1)?;
    mask.broadcast_shape_binary_op(a.0)?
        .broadcast_shape_binary_op(b.0)
}

pub(super) fn powi_shape(base: &Shape, powers: &Shape, dtype: DType) -> Result<Shape> {
    if !dtype.is_int() {
        return Err(Error::InvalidArgument {
            op: "powi",
            reason: "expected integer powers",
        });
    }
    base.broadcast_shape_binary_op(powers)
}

pub(crate) fn special(c: &Context) -> Result<Vec<InferredTensor>> {
    let x = c.x();
    let d = x.dims();
    let p = c.p;
    let hits = d.contains(&0).then_some(0);
    match c.id {
        Cast => c.one(d, c.dtype()?),
        WhereCond => {
            let (a, b) = (&c.xs[1], &c.xs[2]);
            let shape = where_shape(&x.shape, x.dtype, (&a.shape, a.dtype), (&b.shape, b.dtype))?;
            c.one(shape.dims(), a.dtype)
        }
        MaskFill | MaskSelect | MaskedSoftmax => {
            require_mask(c.xs[1].dtype)?;
            let s = c.broadcast()?;
            if c.id == MaskSelect {
                return Ok(vec![
                    c.dynamic(vec![s.dims().contains(&0).then_some(0)], x.dtype),
                ]);
            }
            if c.id == MaskedSoftmax {
                c.axis()?;
                same_shape(s.dims(), d)?;
            }
            c.like(s.dims())
        }
        Powi => c.like(powi_shape(&x.shape, &c.xs[1].shape, c.xs[1].dtype)?.dims()),
        OneHot | OneHotFill | OneHotAs => {
            let mut out = d.to_vec();
            let n = c.n()?;
            if n == 0 {
                return Err(Error::InvalidClassCount { num_classes: n });
            }
            out.insert(
                if c.id == OneHot {
                    d.len()
                } else {
                    resolve(c.dim()?, d.len() + 1)?
                },
                n,
            );
            c.one(
                &out,
                if c.id == OneHot {
                    DType::F32
                } else {
                    c.dtype()?
                },
            )
        }
        Argwhere => Ok(vec![c.dynamic(vec![hits, Some(d.len())], DType::I64)]),
        Nonzero => Ok(vec![c.dynamic(vec![hits], DType::I64); d.len()]),
        LengthsToMask => {
            c.require(d.len() == 1, "expected a vector")?;
            Ok(vec![c.dynamic(
                vec![Some(d[0]), p.n.or_else(|| (d[0] == 0).then_some(0))],
                DType::U8,
            )])
        }
        BinCount | Histogram => {
            let dtype = if c.xs.len() == 2 {
                same_shape(d, c.xs[1].dims())?;
                DType::F64
            } else {
                DType::I64
            };
            if c.id == BinCount {
                c.require(d.len() == 1, "expected a vector")?;
                let (min, max) = p.bin_bounds.unwrap_or((0, usize::MAX));
                let lower = min.max(usize::from(d[0] != 0));
                c.require(lower <= max, "invalid bin count bounds")?;
                let bins = (d[0] == 0 || lower == max).then_some(lower);
                return Ok(vec![c.dynamic(vec![bins], dtype)]);
            }
            let n = c.n()?;
            c.require(n > 0, "expected positive bins")?;
            Ok(vec![
                c.tensor(&[n], dtype),
                c.tensor(&[add(n, 1)?], DType::F64),
            ])
        }
        UniqueWithCounts => {
            let count = hits.or_else(|| d.iter().all(|&n| n == 1).then_some(1));
            Ok(vec![
                c.dynamic(vec![count], x.dtype),
                c.dynamic(vec![count], DType::I64),
            ])
        }
        RngRand | RngRandn | RngRandint | RngRandperm | RngMultinomial => {
            c.require(
                d.is_empty() && x.dtype == DType::I64,
                "expected a scalar i64 RNG state",
            )?;
            let draw = match c.id {
                RngRandperm => c.tensor(&[c.n()?], DType::I64),
                RngMultinomial => {
                    let mut shape = c.xs[1].dims().to_vec();
                    *shape.last_mut().ok_or(c.err("expected a class axis"))? = c.n()?;
                    c.tensor(&shape, DType::I64)
                }
                _ => {
                    let dtype = c.dtype()?;
                    c.require(
                        dtype.is_int() == (c.id == RngRandint),
                        "invalid random output dtype",
                    )?;
                    c.tensor(&c.sizes()?, dtype)
                }
            };
            Ok(vec![draw, c.tensor(&[], DType::I64)])
        }
        Categorical | Multinomial => {
            let mut out = d.to_vec();
            out.pop().ok_or(c.err("expected a class axis"))?;
            if c.id == Multinomial {
                out.push(c.n()?);
            }
            c.one(&out, DType::I64)
        }
        Quantize | QuantizeDynamic | Dequantize => {
            let s = match p.dim {
                Some(a) => vec![d[resolve(a, d.len())?]],
                None => vec![],
            };
            if c.id == QuantizeDynamic {
                return Ok(vec![
                    c.tensor(d, DType::U8),
                    c.tensor(&s, DType::F64),
                    c.tensor(&s, DType::U8),
                ]);
            }
            same_shape(c.xs[1].dims(), &s)?;
            c.require(
                c.xs[1].dtype.is_float()
                    && c.xs[2].dtype.is_int()
                    && (c.xs[2].dims().is_empty() || c.xs[2].dims() == s),
                "invalid quantization parameters",
            )?;
            let dtype = if c.id == Quantize {
                DType::U8
            } else {
                let t = c.dtype()?;
                c.require(t.is_float(), "expected floating output")?;
                t
            };
            c.one(d, dtype)
        }
        _ => Err(c.err("unexpected inference rule")),
    }
}
