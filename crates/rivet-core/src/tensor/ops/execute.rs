//! Registry-driven execution. Inference and result checking happen once per
//! dynamic call. Direct typed calls can use the same kernel without building
//! a vector of metadata.
use super::{OpId, OpOutput, OpParams, OutputSpec, Primitive};
use crate::{DType, Error, Result, Shape, Tensor, TensorIndex};

use crate::{ExclusiveOperand, ExclusiveTensor, Generator, KernelSignature};

#[derive(Debug)]
#[non_exhaustive]
pub enum OpResult {
    Tensor(Tensor),
    Pair(Tensor, Tensor),
    Triple(Tensor, Tensor, Tensor),
    List(Vec<Tensor>),
    Bool(bool),
    Index(usize),
    Iterator(crate::TensorDimIter),
}

impl From<crate::TensorDimIter> for OpResult {
    fn from(iter: crate::TensorDimIter) -> Self {
        Self::Iterator(iter)
    }
}
impl From<Tensor> for OpResult {
    fn from(t: Tensor) -> Self {
        Self::Tensor(t)
    }
}
impl From<(Tensor, Tensor)> for OpResult {
    fn from((a, b): (Tensor, Tensor)) -> Self {
        Self::Pair(a, b)
    }
}
impl From<(Tensor, Tensor, Tensor)> for OpResult {
    fn from((a, b, c): (Tensor, Tensor, Tensor)) -> Self {
        Self::Triple(a, b, c)
    }
}
impl From<Vec<Tensor>> for OpResult {
    fn from(ts: Vec<Tensor>) -> Self {
        Self::List(ts)
    }
}
impl From<bool> for OpResult {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<usize> for OpResult {
    fn from(v: usize) -> Self {
        Self::Index(v)
    }
}

pub(crate) trait CheckedOutput {
    fn matches(&self, spec: &OutputSpec) -> bool;
}

fn matches_tensor(spec: &OutputSpec, i: usize, t: &Tensor) -> bool {
    spec.tensors.get(i).is_some_and(|s| {
        s.dtype == t.dtype()
            && &s.device == t.device()
            && s.shape.len() == t.rank()
            && s.shape
                .iter()
                .zip(t.dims())
                .all(|(a, &b)| a.is_none_or(|n| n == b))
    })
}

impl CheckedOutput for Tensor {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Tensor && matches_tensor(spec, 0, self)
    }
}
impl CheckedOutput for (Tensor, Tensor) {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Pair
            && matches_tensor(spec, 0, &self.0)
            && matches_tensor(spec, 1, &self.1)
    }
}
impl CheckedOutput for (Tensor, Tensor, Tensor) {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Triple
            && matches_tensor(spec, 0, &self.0)
            && matches_tensor(spec, 1, &self.1)
            && matches_tensor(spec, 2, &self.2)
    }
}
impl CheckedOutput for Vec<Tensor> {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::List
            && spec.tensors.len() == self.len()
            && self
                .iter()
                .enumerate()
                .all(|(i, t)| matches_tensor(spec, i, t))
    }
}
impl CheckedOutput for bool {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Bool
    }
}
impl CheckedOutput for usize {
    fn matches(&self, spec: &OutputSpec) -> bool {
        spec.output == OpOutput::Index
    }
}
impl CheckedOutput for OpResult {
    fn matches(&self, spec: &OutputSpec) -> bool {
        let check = |i, t: &Tensor| matches_tensor(spec, i, t);
        match (self, spec.output) {
            (Self::Iterator(it), OpOutput::Iterator) => Some(it.len()) == spec.iterator_len,
            (Self::Tensor(t), OpOutput::Tensor) => check(0, t),
            (Self::Pair(a, b), OpOutput::Pair) => check(0, a) && check(1, b),
            (Self::Triple(a, b, c), OpOutput::Triple) => check(0, a) && check(1, b) && check(2, c),
            (Self::List(ts), OpOutput::List) => {
                spec.tensors.len() == ts.len() && ts.iter().enumerate().all(|(i, t)| check(i, t))
            }
            (Self::Bool(_), OpOutput::Bool) | (Self::Index(_), OpOutput::Index) => true,
            _ => false,
        }
    }
}

type ExecuteFn = fn(&Primitive, &[&Tensor], &OpParams, Option<&mut Generator>) -> Result<OpResult>;
type ExclusiveFn = fn(&mut ExclusiveTensor, ExclusiveOperand<'_>, &OpParams) -> Result<()>;

/// The declaration supplies the callable and its backend contract together.
/// Shared and exclusive calls have different borrowing requirements.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Binding {
    execute_fn: ExecuteFn,
    pub(super) exclusive_fn: Option<ExclusiveFn>,
    signature: Option<KernelSignature>,
}

impl Binding {
    pub(crate) const fn shared(signature: Option<KernelSignature>, execute_fn: ExecuteFn) -> Self {
        Self {
            execute_fn,
            exclusive_fn: None,
            signature,
        }
    }

    pub(crate) const fn exclusive(run: ExclusiveFn) -> Self {
        Self {
            execute_fn: |def, _, _, rng| {
                def.reject_generator(rng)?;
                Err(def.invalid("requires exclusive tensor access"))
            },
            exclusive_fn: Some(run),
            signature: Some(KernelSignature::Exclusive),
        }
    }
}

impl Primitive {
    fn decode_shared(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        rng: Option<&mut Generator>,
    ) -> Result<OpResult> {
        let def = self.id.primitive();
        def.decode(|| {
            if !def.schema.inputs.accepts(inputs.len()) {
                return Err(def.invalid("wrong number of tensor operands"));
            }
            (def.id.binding().execute_fn)(def, inputs, params, rng)
        })
    }

    /// Whether this operation has a shared-input apply signature.
    pub const fn can_apply(&self) -> bool {
        !self.can_apply_exclusive()
    }

    /// Whether this operation requires exclusive storage access.
    pub const fn can_apply_exclusive(&self) -> bool {
        self.id.binding().exclusive_fn.is_some()
    }

    pub(crate) const fn accepts_signature(&self, signature: KernelSignature) -> bool {
        match self.id.binding().signature {
            Some(expected) => expected as usize == signature as usize,
            None => false,
        }
    }

    /// Whether generic execution dispatches directly to a backend kernel.
    pub const fn uses_kernel_dispatch(&self) -> bool {
        self.id.binding().signature.is_some()
    }

    /// Validate the registered call, infer its result and execute the bound implementation.
    pub fn bind(&self, inputs: &[&Tensor], params: &OpParams) -> Result<OpResult> {
        self.decode_shared(inputs, params, None)
    }

    /// Bind a random operation to a caller-owned stream.
    pub fn bind_with_rng(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        rng: &mut Generator,
    ) -> Result<OpResult> {
        self.decode_shared(inputs, params, Some(rng))
    }

    fn invalid(&self, reason: &'static str) -> Error {
        Error::InvalidArgument {
            op: self.name,
            reason,
        }
    }

    pub(crate) fn reject_generator(&self, rng: Option<&mut Generator>) -> Result<()> {
        if rng.is_some() {
            return Err(self.invalid("unexpected generator"));
        }
        Ok(())
    }

    pub(crate) fn checked(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        run: impl FnOnce(&OutputSpec) -> Result<OpResult>,
    ) -> Result<OpResult> {
        self.checked_output(inputs, params, run)
    }

    pub(super) fn checked_output<R: CheckedOutput>(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        run: impl FnOnce(&OutputSpec) -> Result<R>,
    ) -> Result<R> {
        let specs: Vec<_> = inputs.iter().map(|t| t.spec().clone()).collect();
        let expected = self.infer_registered(&specs, &params.infer_options())?;
        let result = run(&expected)?;
        if !result.matches(&expected) {
            return Err(self.invalid("execution result disagrees with inferred output"));
        }
        Ok(result)
    }

    pub(crate) fn run_random(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        rng: Option<&mut Generator>,
        run: impl FnOnce(&OutputSpec, &mut Generator) -> Result<OpResult>,
    ) -> Result<OpResult> {
        self.checked(inputs, params, |expected| {
            let mut local;
            let stream = match rng {
                Some(stream) => stream,
                None => {
                    local = Generator::from_entropy()?;
                    &mut local
                }
            };
            run(expected, stream)
        })
    }
}

impl Tensor {
    /// Operations with a shared-input execution signature, in registry order.
    pub fn apply_ops() -> impl Iterator<Item = OpId> {
        OpId::ALL
            .iter()
            .copied()
            .filter(|id| id.primitive().can_apply())
    }

    /// Apply a registered operation to borrowed inputs without implicit casts.
    pub fn apply(op: OpId, inputs: &[&Tensor], params: &OpParams) -> Result<OpResult> {
        op.primitive().bind(inputs, params)
    }

    /// Draw from a caller-owned stream without reseeding it.
    pub fn apply_with_rng(
        op: OpId,
        inputs: &[&Tensor],
        params: &OpParams,
        rng: &mut crate::Generator,
    ) -> Result<OpResult> {
        op.primitive().bind_with_rng(inputs, params, rng)
    }
}

// Convert registry arguments to the typed inputs and parameters of a named call.
macro_rules! adapters {
    ($($sig:ident($inputs:ty, $params:ty) |$id:ident, $xs:ident, $pattern:pat_param| => ($values:expr, $args:expr);)+) => {
        $(
            pub(crate) fn $sig<R,const BIND: bool>(call: super::decode::Call<BIND>,
                op: impl for<'a> crate::PrimitiveOp<$inputs, $params, Output = R>,
                $xs: &[&Tensor],
                params: &OpParams,
            ) -> Result<R> {
                let $id = op.id();
                let $pattern = params else { return Err(invalid_params($id)) };
                call.run(op, $values, $args)
            }
        )+
    };
}

pub(super) fn invalid_params(id: OpId) -> Error {
    Error::InvalidArgument {
        op: id.name(),
        reason: "incompatible operation parameters",
    }
}

fn flatten_dim(x: &Tensor, dim: isize) -> Result<usize> {
    if x.rank() == 0 {
        Ok(0)
    } else {
        x.normalize_axis(dim)
    }
}

pub(super) fn normalized_axes(x: &Tensor, dims: &[isize]) -> Result<Vec<usize>> {
    dims.iter().map(|&i| x.normalize_axis(i)).collect()
}

fn concrete_dims(id: OpId, shape: &[i128]) -> Result<Vec<usize>> {
    shape
        .iter()
        .map(|&n| usize::try_from(n).map_err(|_| invalid_params(id)))
        .collect()
}

fn axis_at(id: OpId, dims: &[isize], i: usize) -> Result<isize> {
    let [a, b] = dims else {
        return Err(invalid_params(id));
    };
    Ok(if i == 0 { *a } else { *b })
}

adapters! {
    size1([&'a Tensor; 1], (usize, crate::SpatialLayout)) |id, x, OpParams::Size1d{size,layout}| => ([x[0]], (*size, *layout));
    size2([&'a Tensor; 1], ([usize;2], crate::SpatialLayout)) |id, x, OpParams::Size2d{size,layout}| => ([x[0]], (*size, *layout));
    bilinear([&'a Tensor; 1], ([usize;2], bool, crate::SpatialLayout)) |id, x, OpParams::Bilinear{size,align_corners,layout}| => ([x[0]], (*size, *align_corners, *layout));
    split_sizes([&'a Tensor; 1], (&'a [usize], usize)) |id, x, OpParams::SplitSizes{sizes, dim}| => ([x[0]], (sizes, x[0].normalize_axis(*dim)?));
    move_axis([&'a Tensor; 1], (isize, isize)) |id, x, OpParams::MoveDim{source, destination}| => ([x[0]], (*source, *destination));
    move_axes([&'a Tensor; 1], (&'a [isize], &'a [isize])) |id, x, OpParams::MoveDims{source, destination}| => ([x[0]], (source, destination));
    roll([&'a Tensor; 1], (i32, usize)) |id, x, OpParams::Roll{shift, dim}| => ([x[0]], (*shift, x[0].normalize_axis(*dim)?));
    roll_axes([&'a Tensor; 1], (&'a [i32], &'a [isize])) |id, x, OpParams::RollDims{shifts, dims}| => ([x[0]], (shifts, dims));
    repeat_sizes([&'a Tensor; 1], Shape) |id, x, OpParams::Repeats(s)| => ([x[0]], Shape::from(s.as_slice()));
    narrow([&'a Tensor; 1], (usize, usize, usize)) |id, x, OpParams::Narrow{dim, start, len}| => ([x[0]], (x[0].normalize_axis(*dim)?, *start, *len));
    unfold([&'a Tensor; 1], (usize, usize, usize)) |id, x, OpParams::Unfold{dim, size, step}| => ([x[0]], (x[0].normalize_axis(*dim)?, *size, *step));
    index([&'a Tensor; 1], usize) |id, x, OpParams::Index(i)| => ([x[0]], *i);
    index_axis([&'a Tensor; 1], (usize, usize)) |id, x, OpParams::GetOnDim{dim, index}| => ([x[0]], (x[0].normalize_axis(*dim)?, *index));
    pair_index([&'a Tensor; 2], usize) |id, x, OpParams::Index(i)| => ([x[0], x[1]], *i);
    count([&'a Tensor; 2], usize) |id, x, OpParams::Count(n)| => ([x[0], x[1]], *n);
    power([&'a Tensor; 1], u32) |id, x, OpParams::Power(n)| => ([x[0]], *n);
    offset([&'a Tensor; 1], isize) |id, x, OpParams::Offset(i)| => ([x[0]], *i);
    diagonal([&'a Tensor; 1], (isize, usize, usize)) |id, x, OpParams::Diagonal{offset, dim1, dim2}| => ([x[0]], (*offset, x[0].normalize_axis(*dim1)?, x[0].normalize_axis(*dim2)?));
    grid(&'a [&'a Tensor], crate::GridIndexing) |id, x, OpParams::GridIndexing(g)| => (x, *g);
    unary([&'a Tensor; 1], ()) |id, x, OpParams::None| => ([x[0]], ());
    binary([&'a Tensor; 2], ()) |id, x, OpParams::None| => ([x[0], x[1]], ());
    insert_axis([&'a Tensor; 1], usize) |id, x, OpParams::Dim(d)| => ([x[0]], x[0].normalize_insert_axis(*d)?);
    flatten_axis([&'a Tensor; 1], usize) |id, x, OpParams::Dim(d)| => ([x[0]], flatten_dim(x[0], *d)?);
    axis([&'a Tensor; 1], usize) |id, x, OpParams::Dim(d)| => ([x[0]], x[0].normalize_axis(*d)?);
    pair_axis([&'a Tensor; 2], usize) |id, x, OpParams::Dim(d)| => ([x[0], x[1]], x[0].normalize_axis(*d)?);
    triple_axis([&'a Tensor; 3], usize) |id, x, OpParams::Dim(d)| => ([x[0], x[1], x[2]], x[0].normalize_axis(*d)?);
    axis_keep([&'a Tensor; 1], (usize, bool)) |id, x, OpParams::DimKeep{dim, keepdim}| => ([x[0]], (x[0].normalize_axis(*dim)?, *keepdim));
    correction([&'a Tensor; 1], (usize, usize)) |id, x, OpParams::Correction{dim, correction}| => ([x[0]], (x[0].normalize_axis(*dim)?, *correction));
    split([&'a Tensor; 1], (usize, usize)) |id, x, OpParams::Split{dim, size}| => ([x[0]], (*size, x[0].normalize_axis(*dim)?));
    repeat([&'a Tensor; 1], (usize, usize)) |id, x, OpParams::Split{dim, size}| => ([x[0]], (x[0].normalize_axis(*dim)?, *size));
    sort([&'a Tensor; 1], (usize, bool)) |id, x, OpParams::Sort{dim, descending}| => ([x[0]], (x[0].normalize_axis(*dim)?, *descending));
    top_k([&'a Tensor; 1], (usize, usize, bool, bool)) |id, x, OpParams::TopK{k, dim, largest, sorted}| => ([x[0]], (*k, x[0].normalize_axis(*dim)?, *largest, *sorted));
    axes([&'a Tensor; 1], &'a [usize]) |id, x, OpParams::Dims(d)| => ([x[0]], &normalized_axes(x[0], d)?);
    signed_axes([&'a Tensor; 1], &'a [isize]) |id, x, OpParams::Dims(d)| => ([x[0]], d);
    two_axes([&'a Tensor; 1], (usize, usize)) |id, x, OpParams::Dims(d)| => ([x[0]], (x[0].normalize_axis(axis_at(id, d, 0)?)?, x[0].normalize_axis(axis_at(id, d, 1)?)?));
    flatten_axes([&'a Tensor; 1], (usize, usize)) |id, x, OpParams::Dims(d)| => ([x[0]], (flatten_dim(x[0], axis_at(id, d, 0)?)?, flatten_dim(x[0], axis_at(id, d, 1)?)?));
    infer_shape([&'a Tensor; 1], &'a [i128]) |id, x, OpParams::Shape(s)| => ([x[0]], s);
    shape([&'a Tensor; 1], Vec<usize>) |id, x, OpParams::Shape(s)| => ([x[0]], concrete_dims(id, s)?);
    cast([&'a Tensor; 1], DType) |id, x, OpParams::DType(t)| => ([x[0]], *t);
    slice([&'a Tensor; 1], &'a [TensorIndex]) |id, x, OpParams::Slice(s)| => ([x[0]], s);
    einsum(&'a [&'a Tensor], &'a str) |id, x, OpParams::Equation(e)| => (x, e);
}

pub(crate) fn optional_axis<R, const BIND: bool>(
    call: super::decode::Call<BIND>,
    op: impl for<'a> crate::PrimitiveOp<[&'a Tensor; 1], Option<isize>, Output = R>,
    x: &[&Tensor],
    p: &OpParams,
) -> Result<R> {
    let dim = match p {
        OpParams::None => None,
        OpParams::Dim(d) => Some(*d),
        _ => return Err(invalid_params(op.id())),
    };
    call.run(op, [x[0]], dim)
}

macro_rules! adapter {
    (@kernel $signature:ident, |$def:ident, $xs:ident, $p:ident| $body:expr) => {
        $crate::tensor::ops::execute::Binding::shared(Some($crate::KernelSignature::$signature), |$def, $xs, $p, rng| {
            $def.reject_generator(rng)?;
            $body
        })
    };
    (@composite_call |$xs:ident, $p:ident| $body:expr) => {
        $crate::tensor::ops::execute::Binding::shared(None, |def, $xs, $p, rng| {
            def.reject_generator(rng)?;
            def.checked($xs, $p, |_| $body)
        })
    };
    (@composite Tensor $id:ident random_method) => {
        $crate::tensor::ops::execute::Binding::shared(None, |def, xs, p, rng| {
            def.run_random(xs, p, rng, |_, stream| {
                if !matches!(p, $crate::OpParams::None) {
                    return Err($crate::tensor::ops::execute::invalid_params(def.id));
                }
                $crate::bind($crate::primitives::$id, [xs[0]], stream).map(Into::into)
            })
        })
    };
    ($id:ident,$rule:ident,random) => {
        $crate::tensor::ops::execute::Binding::shared(Some($crate::KernelSignature::Factory), |def, xs, p, rng| {
            def.run_random(xs, p, rng, |_, stream| {
                $crate::tensor::ops::decode::Random::draw($crate::primitives::$id, xs, p, stream).map(Into::into)
            })
        })
    };
    ($id:ident,$rule:ident,exclusive $(($policy:ident))?) => {
        $crate::tensor::ops::execute::Binding::exclusive(
            |dest, other, p| $crate::tensor::ops::decode::Mutate::apply($crate::primitives::$id, dest, other, p)
        )
    };
    ($id:ident,$rule:ident,Factory) => {
        $crate::tensor::ops::execute::adapter!(@kernel Factory, |def, xs, p| {
            $crate::tensor::ops::decode::Decode::apply($crate::primitives::$id, xs, p).map(Into::into)
        })
    };
    (@composite Tensor $id:ident advanced) => {
        $crate::tensor::ops::execute::adapter!(@composite_call |xs, p| $crate::tensor::ops::stateful::advanced(xs, p))
    };
    ($id:ident,join,Join) => {
        $crate::tensor::ops::execute::adapter!(@kernel Join, |def, xs, p| {
            let $crate::OpParams::Dim(dim) = p else {
                return Err($crate::tensor::ops::execute::invalid_params(def.id));
            };
            let axis = if def.id == $crate::OpId::Stack { xs[0].normalize_insert_axis(*dim)? } else { xs[0].normalize_axis(*dim)? };
            $crate::bind($crate::primitives::$id, xs, axis).map(Into::into)
        })
    };
    ($id:ident,$rule:ident,Typed(Point) [$key:ident]) => {
        $crate::tensor::ops::execute::adapter!(@point $id $key)
    };
    (@point $id:ident rhs) => { $crate::tensor::ops::execute::adapter!(@scalar $id) };
    (@point $id:ident scalar) => { $crate::tensor::ops::execute::adapter!(@scalar $id) };
    (@point $id:ident value) => { $crate::tensor::ops::execute::adapter!(@scalar $id) };
    (@point $id:ident $key:ident) => {
        $crate::tensor::ops::execute::adapter!(@typed $id Point [$key])
    };
    (@scalar $id:ident) => {
        $crate::tensor::ops::execute::adapter!(@kernel Point, |def, xs, p| {
            let $crate::OpParams::Scalar(s) = p else {
                return Err($crate::tensor::ops::execute::invalid_params(def.id));
            };
            $crate::tensor::ops::with_op_scalar!(*s, |v| $crate::bind($crate::primitives::$id, [xs[0]], v)).map(Into::into)
        })
    };
    ($id:ident,$rule:ident,Typed($kind:ident) [$($param:ident),*]) => {
        $crate::tensor::ops::execute::adapter!(@typed $id $kind [$($param),*])
    };
    (@typed $id:ident $kind:ident [$($param:ident),*]) => {
        $crate::tensor::ops::execute::adapter!(@kernel $kind, |def, xs, p| {
            let inputs = xs.try_into().map_err(|_| $crate::tensor::ops::execute::invalid_params(def.id))?;
            let params = $crate::tensor::ops::execute::adapter!(@params $kind [$($param),*] def xs p);
            $crate::bind($crate::primitives::$id, inputs, params).map(Into::into)
        })
    };
    (@params Structured [] $def:ident $xs:ident $p:ident) => {{
        if !matches!($p, $crate::OpParams::None) {
            // Preserve inference errors before rejecting unexpected parameters.
            return $def.checked($xs, $p, |_| Err($crate::Error::InvalidArgument {
                op: $def.name, reason: "invalid kernel parameters",
            }));
        }
    }};
    (@params $kind:ident [] $def:ident $xs:ident $p:ident) => {{
        if !matches!($p, $crate::OpParams::None) {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        }
    }};
    (@params Point [mul,add] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Affine {mul,add} = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        (*mul,*add)
    }};
    (@params Point [exponent] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Exponent(v) = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        *v
    }};
    (@params Point [alpha] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Alpha(v) = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        *v
    }};
    (@params Point [negative_slope] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::NegativeSlope(v) = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        *v
    }};
    (@params Point [decimals] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Decimals(v) = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        *v
    }};
    (@params Reduction [dims] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Dims(dims) = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        &$crate::tensor::ops::execute::normalized_axes($xs[0], dims)?[..]
    }};
    (@params Reduction [dims,keepdim] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::DimsKeep {dims,keepdim} = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        (dims.as_slice(), *keepdim)
    }};
    (@params Reduction [dim,correction] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Correction {dim,correction} = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        ($xs[0].normalize_axis(*dim)?,*correction)
    }};
    (@params Reduction [dims,keepdim,correction] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Stats {dims, keepdim, correction} = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        (dims.as_slice(), *keepdim, *correction)
    }};
    (@params $kind:ident [dim] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Dim(dim) = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        if $def.id == $crate::OpId::Cumsum && $xs[0].rank() == 0 {0usize} else { $xs[0].normalize_axis(*dim)? }
    }};
    ($id:ident,$rule:ident,Output) => {
        $crate::tensor::ops::execute::adapter!(@kernel Structured, |def, xs, p| {
            $crate::tensor::ops::decode::Decode::apply($crate::primitives::$id, xs, p).map(Into::into)
        })
    };
    ($id:ident,$rule:ident,Structured) => {
        $crate::tensor::ops::execute::adapter!($id, $rule, Output)
    };
    (@composite Tensor $id:ident scalar) => {
        $crate::tensor::ops::execute::adapter!(@composite_call |xs, p| {
            let $crate::OpParams::Scalar(s) = p else {
                return Err($crate::tensor::ops::execute::invalid_params(
                    $crate::OpId::$id,
                ));
            };
            $crate::tensor::ops::with_op_scalar!(*s, |v| $crate::bind($crate::primitives::$id, [xs[0]], v)).map(Into::into)
        })
    };
    (@composite Tensor $id:ident clamp) => {
        $crate::tensor::ops::execute::adapter!(@composite_call |xs, p| {
            let $crate::OpParams::Clamp { min, max } = p else {
                return Err($crate::tensor::ops::execute::invalid_params(
                    $crate::OpId::$id,
                ));
            };
            // Both bounds must have the input dtype before calling the typed method.
            $crate::tensor::ops::infer::same_dtype(xs[0].dtype(), min.dtype())?;
            $crate::tensor::ops::infer::same_dtype(xs[0].dtype(), max.dtype())?;
            macro_rules! bounds {
                ($ty:ty, $variant:ident) => {
                    if let ($crate::OpScalar::$variant(lo), $crate::OpScalar::$variant(hi)) = (*min, *max) {
                        return $crate::bind($crate::primitives::$id, [xs[0]], (lo, hi)).map(Into::into);
                    }
                };
            }
            $crate::tensor::for_each_dtype!(bounds);
            Err($crate::tensor::ops::execute::invalid_params($crate::OpId::$id))
        })
    };
    (@result Tensor) => { $crate::Tensor };
    (@result List) => { Vec<$crate::Tensor> };
    (@result Iterator) => { $crate::TensorDimIter };
    (@composite $output:ident $id:ident $sig:ident) => {
        $crate::tensor::ops::execute::adapter!(@composite_call |inputs, params| {
            let result: $crate::tensor::ops::execute::adapter!(@result $output) =
                $crate::tensor::ops::execute::$sig($crate::tensor::ops::decode::Call::<true>, $crate::primitives::$id, inputs, params)?;
            Ok(result.into())
        })
    };
    (@view $output:ident $id:ident $sig:ident) => {
        $crate::tensor::ops::execute::Binding::shared(None, |def, inputs, params, rng| {
            def.reject_generator(rng)?;
            def.checked(inputs, params, |_| {
                let result: $crate::tensor::ops::execute::adapter!(@result $output) =
                    $crate::tensor::ops::execute::$sig($crate::tensor::ops::decode::Call::<true>, $crate::primitives::$id, inputs, params)?;
                $crate::tensor::ops::special::view(def.id, inputs, result)
            })
        })
    };
}
pub(crate) use adapter;
