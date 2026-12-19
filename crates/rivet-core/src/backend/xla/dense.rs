//! Translate validated primitive metadata to slice kernels.
use crate::{
    BufferElement, DType, Error, HostStorageMutRef, HostStorageRef, OpId, OpParams as P, OpScalar,
    Result, TensorSpec,
};
use half::{bf16, f16};
use rivet_kernels::{
    Broadcast, Number, arithmetic as math,
    ordering::{self, Selection},
    stats,
};

pub(crate) struct Input<'a> {
    pub spec: &'a TensorSpec,
    pub data: HostStorageRef<'a>,
}
pub(crate) struct Output<'a> {
    pub dims: &'a [usize],
    pub data: HostStorageMutRef<'a>,
}
impl<'a> Input<'a> {
    fn slice<T: BufferElement>(&self) -> Result<&'a [T]> {
        Ok(T::read(self.data)?)
    }
    fn dims(&self) -> &[usize] {
        self.spec.dims()
    }
    fn map(&self, dims: &[usize]) -> Result<Broadcast> {
        Broadcast::new(self.dims(), dims).ok_or(Error::StorageOutOfBounds)
    }
}
impl Output<'_> {
    fn slice<T: BufferElement>(&mut self) -> Result<&mut [T]> {
        Ok(T::write(match &mut self.data {
            HostStorageMutRef::U8(v) => HostStorageMutRef::U8(v),
            HostStorageMutRef::U32(v) => HostStorageMutRef::U32(v),
            HostStorageMutRef::I16(v) => HostStorageMutRef::I16(v),
            HostStorageMutRef::I32(v) => HostStorageMutRef::I32(v),
            HostStorageMutRef::I64(v) => HostStorageMutRef::I64(v),
            HostStorageMutRef::BF16(v) => HostStorageMutRef::BF16(v),
            HostStorageMutRef::F16(v) => HostStorageMutRef::F16(v),
            HostStorageMutRef::F32(v) => HostStorageMutRef::F32(v),
            HostStorageMutRef::F64(v) => HostStorageMutRef::F64(v),
        })?)
    }
}
fn scalar<T: BufferElement>(s: OpScalar) -> Result<T> {
    macro_rules! get {
        ($ty:ty,$kind:ident) => {
            if let OpScalar::$kind(v) = s {
                return Ok(T::read(HostStorageRef::$kind(&[v]))?[0]);
            }
        };
    }
    crate::tensor::for_each_dtype!(get);
    Err(Error::StorageOutOfBounds)
}
fn invalid(id: OpId) -> Error {
    Error::InvalidArgument {
        op: id.name(),
        reason: "invalid host kernel parameters",
    }
}

use rivet_kernels::{
    ReduceElement,
    mask::{self, Close},
    quantization as quant,
};
macro_rules! with_type {
    ($dtype:expr,|$ty:ident| $expr:expr) => {{
        macro_rules! run {
            ($t:ty) => {{
                type $ty = $t;
                $expr
            }};
        }
        match $dtype {
            DType::U8 => run!(u8),
            DType::U32 => run!(u32),
            DType::I16 => run!(i16),
            DType::I32 => run!(i32),
            DType::I64 => run!(i64),
            DType::F32 => run!(f32),
            DType::F64 => run!(f64),
            DType::F16 => run!(f16),
            DType::BF16 => run!(bf16),
        }
    }};
}
impl Input<'_> {
    fn floats(&self) -> Result<std::borrow::Cow<'_, [f64]>> {
        if self.spec.dtype == DType::F64 {
            return Ok(self.slice::<f64>()?.into());
        }
        with_type!(self.spec.dtype, |V| Ok(self
            .slice::<V>()?
            .iter()
            .map(|&v| ReduceElement::to_f64(v))
            .collect()))
    }
    fn integers(&self) -> Result<std::borrow::Cow<'_, [i64]>> {
        if self.spec.dtype == DType::I64 {
            return Ok(self.slice::<i64>()?.into());
        }
        if !self.spec.dtype.is_int() {
            return Err(Error::UnsupportedDTypeForOp {
                op: "indices",
                dtype: self.spec.dtype,
            });
        }
        with_type!(self.spec.dtype, |V| Ok(self
            .slice::<V>()?
            .iter()
            .map(|&v| v.integer() as i64)
            .collect()))
    }
}
fn random(id: OpId, p: &P, x: &[Input<'_>], y: &mut [Output<'_>]) -> Result<()> {
    let mut rng = crate::Generator::new(x[0].slice::<i64>()?[0] as u64);
    let [dst, state] = y else {
        return Err(invalid(id));
    };
    let dtype = dst.data.dtype();
    match *p {
        P::RngFloat { .. } => {
            let bits = crate::Tensor::uniform_bits(dtype, "rand")?;
            with_type!(dtype, |V| {
                for v in dst.slice::<V>()? {
                    *v = <V as ReduceElement>::from_f64(if id == OpId::RngRand {
                        rng.uniform(bits)
                    } else {
                        rng.normal()
                    })
                }
            });
        }
        P::RngInteger { low, high, .. } => {
            let width = crate::Tensor::randint_width(low, high, dtype)?;
            with_type!(dtype, |V| {
                for v in dst.slice::<V>()? {
                    *v = V::from_integer(low + i128::from(rng.below(width)))
                }
            });
        }
        P::Count(_) => {
            let out = dst.slice::<i64>()?;
            for (i, v) in out.iter_mut().enumerate() {
                *v = i as i64
            }
            rng.shuffle(out);
        }
        P::Multinomial {
            samples,
            replacement,
        } if samples > 0 => {
            let width = *x[1].dims().last().ok_or_else(|| invalid(id))?;
            let err = |reason| Error::InvalidArgument {
                op: "multinomial",
                reason,
            };
            if width == 0 {
                return Err(err("not enough positive weights"));
            }
            let mut weights = Vec::with_capacity(width);
            let out = dst.slice::<i64>()?;
            with_type!(x[1].spec.dtype, |V| {
                for (row, target) in x[1]
                    .slice::<V>()?
                    .chunks_exact(width)
                    .zip(out.chunks_exact_mut(samples))
                {
                    rivet_kernels::sampling::sample_row(
                        row,
                        replacement,
                        |bits| rng.uniform(bits),
                        &mut weights,
                        target,
                    )
                    .map_err(err)?;
                }
            });
        }
        P::Multinomial { .. } => (),
        _ => return Err(invalid(id)),
    }
    state.slice::<i64>()?[0] = rng.state() as i64;
    Ok(())
}
fn hot(id: OpId, p: &P, x: &Input<'_>, out: &mut Output<'_>) -> Result<()> {
    let (classes, dim, ignore, values) = match *p {
        P::Count(c) => (c, -1, None, None),
        P::OneHotAs {
            num_classes,
            dim,
            ignore_index,
            ..
        } => (num_classes, dim, ignore_index, None),
        P::OneHotFill {
            num_classes,
            dim,
            on_value,
            off_value,
            ignore_index,
        } => (num_classes, dim, ignore_index, Some((on_value, off_value))),
        _ => return Err(invalid(id)),
    };
    let axis = crate::tensor::resolve_axis(dim, out.dims.len())?;
    let stride = out.dims[axis + 1..].iter().product();
    let labels = x.integers()?;
    with_type!(out.data.dtype(), |V| {
        let (on, off) = if let Some((a, b)) = values {
            (scalar::<V>(a)?, scalar::<V>(b)?)
        } else {
            (<V as ReduceElement>::from_f64(1.), V::zero())
        };
        mask::one_hot(
            labels.iter().copied(),
            classes,
            stride,
            ignore,
            on,
            off,
            out.slice()?,
        )
        .map_err(|label| Error::InvalidClassIndex {
            label,
            num_classes: classes,
        })
    })
}
/// Every Host FFI declaration binds an adapter in define_ops!.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Adapter {
    Linear,
    Random,
    OneHot,
    Statistics,
    Ordering,
    Division,
    Indexing,
    Spatial,
    Affine,
    Round,
    Power,
    Close,
    Mask,
    Coordinates,
    Lengths,
    PadSequence,
    StackPadded,
    Quantize,
    Dequantize,
    Unique,
    Counts,
    Covariance,
    Einsum,
}
impl Adapter {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Random => "random",
            Self::OneHot => "one_hot",
            Self::Statistics => "statistics",
            Self::Ordering => "ordering",
            Self::Division => "division",
            Self::Indexing => "indexing",
            Self::Spatial => "spatial",
            Self::Affine => "affine",
            Self::Round => "round",
            Self::Power => "power",
            Self::Close => "close",
            Self::Mask => "mask",
            Self::Coordinates => "coordinates",
            Self::Lengths => "lengths",
            Self::PadSequence => "pad_sequence",
            Self::StackPadded => "stack_padded",
            Self::Quantize => "quantize",
            Self::Dequantize => "dequantize",
            Self::Unique => "unique",
            Self::Counts => "counts",
            Self::Covariance => "covariance",
            Self::Einsum => "einsum",
        }
    }
}
pub(crate) fn run(id: OpId, p: &P, x: &[Input<'_>], y: &mut [Output<'_>]) -> Result<()> {
    let kernel = id
        .primitive()
        .lowering
        .and_then(|reg| reg.host_ffi)
        .ok_or_else(|| invalid(id))?
        .adapter;
    match kernel {
        Adapter::Linear => {
            return match x[0].spec.dtype {
                DType::F32 => linear::apply::<f32>(id, p, x, y[0].slice()?),
                DType::F64 => linear::apply::<f64>(id, p, x, y[0].slice()?),
                dtype => Err(Error::UnsupportedDTypeForOp {
                    op: id.name(),
                    dtype,
                }),
            };
        }
        Adapter::Random => return random(id, p, x, y),
        Adapter::OneHot => return hot(id, p, &x[0], &mut y[0]),
        _ => (),
    }
    macro_rules! dispatch {
        ($ty:ty,$kind:ident) => {
            if x[0].spec.dtype == DType::$kind {
                return typed::<$ty>(kernel, id, p, x, y);
            }
        };
    }
    crate::tensor::for_each_dtype!(dispatch);
    Err(invalid(id))
}
trait Element: BufferElement + Number + PartialOrd + Close {}
impl<T: BufferElement + Number + PartialOrd + Close> Element for T {}

fn typed<E: Element>(
    kernel: Adapter,
    id: OpId,
    p: &P,
    x: &[Input<'_>],
    y: &mut [Output<'_>],
) -> Result<()> {
    use OpId::*;
    let kernel = if id == AdvancedIndex
        && x.len() == 2
        && x[1].spec.dtype == DType::U8
        && matches!(p,P::Advanced{indices,..} if indices.is_empty())
    {
        Adapter::Mask
    } else {
        kernel
    };
    let a = x[0].slice::<E>()?;
    let dims = x[0].dims();
    let (dst, extra) = y.split_first_mut().ok_or_else(|| invalid(id))?;
    let shape = dst.dims;
    let axis = |d| crate::tensor::resolve_axis(d, dims.len());
    match (kernel, p) {
        (Adapter::Statistics, _) => {
            let plan = crate::tensor::ops::infer::reduction_plan(id, dims, &p.infer_options())?;
            let mode = match id {
                Mean | MeanAll | MeanDims | MeanKeepdim => None,
                _ => Some((
                    plan.correction,
                    matches!(
                        id,
                        Std | StdKeepdim | StdDims | StdMean | StdMeanDims | StdWithCorrection
                    ),
                )),
            };
            stats::reduce(
                a,
                dims,
                &plan.axes,
                mode,
                dst.slice()?,
                extra.first_mut().map(Output::slice).transpose()?,
            );
        }
        (Adapter::Ordering, _) => {
            let dim = match p {
                P::Descending(_) => axis(-1)?,
                P::Sort { dim, .. }
                | P::TopK { dim, .. }
                | P::DimKeep { dim, .. }
                | P::Quantile { dim, .. }
                | P::Percentile { dim, .. } => axis(*dim)?,
                _ => return Err(invalid(id)),
            };
            let width = dims[dim];
            let inner = dims[dim + 1..].iter().product();
            let kind = match *p {
                P::Descending(descending) | P::Sort { descending, .. } => Selection::Prefix {
                    k: width,
                    descending,
                    sorted: true,
                },
                P::TopK {
                    k, largest, sorted, ..
                } => Selection::Prefix {
                    k,
                    descending: largest,
                    sorted,
                },
                P::DimKeep { .. } if id == NanMean => Selection::NanMean,
                P::DimKeep { .. } => Selection::Median,
                P::Quantile { q, .. } | P::Percentile { p: q, .. } => {
                    ordering::quantiles(
                        a,
                        width,
                        inner,
                        if id == Percentile { q / 100. } else { q },
                        dst.slice()?,
                    );
                    return Ok(());
                }
                _ => return Err(invalid(id)),
            };
            let (values, indices) = if matches!(id, Argsort | ArgsortLastDim | ArgTopK) {
                (None, Some(dst.slice()?))
            } else {
                (
                    Some(dst.slice()?),
                    extra.first_mut().map(Output::slice).transpose()?,
                )
            };
            thread_local! {static POSITIONS:std::cell::RefCell<Vec<usize>>=const{std::cell::RefCell::new(Vec::new())};}
            POSITIONS.with_borrow_mut(|scratch| {
                ordering::select(a, width, inner, kind, values, indices, scratch);
                // Avoid retaining a large sort workspace on each PJRT worker.
                if scratch.capacity() > 65536 {
                    *scratch = Vec::new()
                }
            });
        }
        (Adapter::Affine, P::Affine { mul, add }) => {
            math::affine(a, E::from_f64(*mul), E::from_f64(*add), dst.slice()?)
        }
        (Adapter::Round, P::Decimals(d)) => {
            let scale = 10i128.pow(d.saturating_neg().clamp(0, 20) as u32);
            for (&v, out) in a.iter().zip(dst.slice::<E>()?) {
                let r = math::round_integer(v.integer(), scale);
                *out = E::from_integer(r);
                if out.integer() != r {
                    return Err(Error::RoundingOverflow { dtype: E::DTYPE });
                }
            }
        }
        (Adapter::Power, _) => {
            let lhs = x[0].map(shape)?;
            let rhs = x[1].map(shape)?;
            let out = dst.slice::<E>()?;
            macro_rules! exponent {
                ($kind:ident) => {
                    if let HostStorageRef::$kind(b) = x[1].data {
                        for (i, v) in out.iter_mut().enumerate() {
                            let e = i64::from(b[rhs.offset(i)]);
                            *v = math::powi(a[lhs.offset(i)], e).ok_or(
                                Error::InvalidIntegerOperand {
                                    op: "powi",
                                    value: e,
                                    reason: if E::DTYPE.is_int() {
                                        "integer bases require nonnegative exponents"
                                    } else {
                                        "floating bases require a signed 32-bit exponent"
                                    },
                                },
                            )?;
                        }
                        return Ok(());
                    }
                };
            }
            exponent!(U8);
            exponent!(U32);
            exponent!(I16);
            exponent!(I32);
            exponent!(I64);
            return Err(invalid(id));
        }
        (Adapter::Division, _) => {
            let kind = match id {
                Remainder | RemainderScalar => math::Division::Mod,
                Fmod | FmodScalar => math::Division::Rem,
                FloorDivide | FloorDivideScalar => math::Division::Floor,
                _ => math::Division::Trunc,
            };
            let c;
            let (b, rhs) = match (p, x) {
                (P::Scalar(s), [_]) => {
                    c = [scalar::<E>(*s)?];
                    (
                        &c[..],
                        Broadcast::new(&[], shape).ok_or_else(|| invalid(id))?,
                    )
                }
                (_, [_, rhs]) => (rhs.slice::<E>()?, rhs.map(shape)?),
                _ => return Err(invalid(id)),
            };
            math::binary(a, &x[0].map(shape)?, b, &rhs, dst.slice()?, |v, w| {
                let (v, w) = if id == RdivScalar { (w, v) } else { (v, w) };
                math::divide(v.integer(), w.integer(), kind)
                    .map(E::from_integer)
                    .ok_or(Error::DivisionByZero { dtype: E::DTYPE })
            })?;
        }
        (
            Adapter::Close,
            P::Close {
                rtol,
                atol,
                equal_nan,
            },
        ) => {
            if !rtol.is_finite() || !atol.is_finite() || *atol < 0. || *rtol < 0. {
                return Err(Error::InvalidTolerance);
            }
            let tol = mask::Tolerance {
                rtol: *rtol,
                atol: *atol,
                equal_nan: *equal_nan,
            };
            let (l, r) = (x[0].map(shape)?, x[1].map(shape)?);
            let b = x[1].slice::<E>()?;
            for (i, o) in dst.slice::<u8>()?.iter_mut().enumerate() {
                *o = a[l.offset(i)].close(b[r.offset(i)], tol) as u8
            }
        }
        (Adapter::Mask, _) => {
            let common = x[0]
                .spec
                .shape
                .broadcast_shape_binary_op(&x[1].spec.shape)?;
            let (l, r) = (x[0].map(common.dims())?, x[1].map(common.dims())?);
            let mask = x[1].slice::<u8>()?;
            let out = dst.slice::<E>()?;
            if id != MaskedMean && x[0].dims() == x[1].dims() {
                if !mask::compact(a, mask, out) {
                    return Err(invalid(id));
                }
            } else if id != MaskedMean {
                let mut target = out.iter_mut();
                for i in 0..common.checked_elem_count()? {
                    if mask[r.offset(i)] != 0 {
                        *target.next().ok_or_else(|| invalid(id))? = a[l.offset(i)]
                    }
                }
                if target.len() != 0 {
                    return Err(invalid(id));
                }
            } else {
                let plan = crate::tensor::ops::infer::reduction_plan(
                    id,
                    common.dims(),
                    &p.infer_options(),
                )?;
                mask::masked_mean(a, mask, common.dims(), &plan.axes, &l, &r, out);
            }
        }
        (Adapter::Coordinates, _) => {
            let mut out = y
                .iter_mut()
                .map(Output::slice)
                .collect::<Result<Vec<_>>>()?;
            if !mask::coordinates(a, dims, &mut out, id == Argwhere) {
                return Err(invalid(id));
            }
        }
        (Adapter::Lengths, P::LengthsToMask { side, .. }) => {
            rivet_kernels::sequence::lengths_to_mask(
                a,
                shape[1],
                *side == crate::PaddingSide::Left,
                dst.slice()?,
            )
            .map_err(|reason| Error::InvalidArgument {
                op: "lengths_to_mask",
                reason,
            })?;
        }
        (Adapter::PadSequence, P::PadSequence { fill, .. })
        | (Adapter::StackPadded, P::StackPadded { fill, .. }) => {
            let left = matches!(
                p,
                P::PadSequence {
                    side: crate::PaddingSide::Left,
                    ..
                }
            );
            let out = dst.slice::<E>()?;
            let size = out.len() / x.len();
            let mut lengths = extra.first_mut().map(Output::slice::<i64>).transpose()?;
            let fill = scalar(*fill)?;
            for (i, src) in x.iter().enumerate() {
                if let Some(lengths) = &mut lengths {
                    lengths[i] = src.dims()[0] as i64;
                }
                rivet_kernels::sequence::pad(
                    src.slice::<E>()?,
                    src.dims(),
                    &shape[1..],
                    fill,
                    left,
                    &mut out[i * size..(i + 1) * size],
                );
            }
        }
        (Adapter::Quantize, P::Quantize { axis: dim })
        | (Adapter::Dequantize, P::Dequantize { axis: dim, .. }) => {
            let inner = if let Some(d) = dim {
                dims[axis(*d)? + 1..].iter().product()
            } else {
                a.len()
            };
            let err = |reason| Error::InvalidArgument {
                op: "quantization",
                reason,
            };
            let ok = if id == QuantizeDynamic {
                let [s, z] = extra else {
                    return Err(invalid(id));
                };
                quant::dynamic(a, inner, s.slice()?, z.slice()?, dst.slice()?)
            } else {
                let scales = x[1].floats()?;
                if scales.iter().any(|s| !s.is_finite() || *s <= 0.) {
                    return Err(err("scales must be finite and positive"));
                }
                let zeros = x[2]
                    .integers()?
                    .iter()
                    .copied()
                    .map(|z| u8::try_from(z).map_err(|_| err("zero points must be in [0, 255]")))
                    .collect::<Result<Vec<_>>>()?;
                if id == Dequantize {
                    with_type!(dst.data.dtype(), |V| quant::dequantize(
                        x[0].slice()?,
                        inner,
                        &scales,
                        &zeros,
                        dst.slice::<V>()?
                    ));
                    true
                } else {
                    quant::quantize(a, inner, &scales, &zeros, dst.slice()?)
                }
            };
            if !ok {
                return Err(err("input must be finite"));
            }
        }
        (Adapter::Indexing, _) => {
            index::apply::<E>(id, p, x, dst.slice()?)?;
        }
        (Adapter::Unique, _) => {
            if !rivet_kernels::counts::unique(a, dst.slice()?, extra[0].slice()?) {
                return Err(invalid(id));
            }
        }
        (Adapter::Counts, _) => {
            let err = |reason| Error::InvalidArgument {
                op: id.name(),
                reason,
            };
            let edges = if let P::Histogram { range, .. } = p {
                let edges = extra[0].slice::<f64>()?;
                rivet_kernels::counts::edges(a, *range, edges).map_err(err)?;
                Some(edges)
            } else {
                None
            };
            let weights = x.get(1).map(Input::floats).transpose()?;
            if let Some(w) = weights {
                rivet_kernels::counts::accumulate(
                    a,
                    edges.as_deref(),
                    Some(&w),
                    dst.slice::<f64>()?,
                )
            } else {
                rivet_kernels::counts::accumulate(a, edges.as_deref(), None, dst.slice::<i64>()?)
            }
            .map_err(err)?;
        }
        (Adapter::Spatial, _) => spatial::apply::<E>(id, p, x, shape, dst.slice()?)?,
        (Adapter::Covariance, P::Correction { dim, correction }) => {
            rivet_kernels::contraction::covariance(a, dims, axis(*dim)?, *correction, dst.slice()?)
        }
        (Adapter::Einsum, P::Equation(s)) => linear::einsum::<E>(s, x, dst.slice()?)?,
        _ => return Err(invalid(id)),
    }
    Ok(())
}

mod index;
mod linear;
mod spatial;
