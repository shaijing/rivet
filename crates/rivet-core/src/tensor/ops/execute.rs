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
        self.bind_with_stream(inputs, params, None)
    }

    /// Bind a random operation to a caller-owned stream.
    pub fn bind_with_rng(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        rng: &mut Generator,
    ) -> Result<OpResult> {
        self.bind_with_stream(inputs, params, Some(rng))
    }

    fn bind_with_stream(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        rng: Option<&mut crate::Generator>,
    ) -> Result<OpResult> {
        let _scope = self.enter();
        let def = self.id.primitive();
        if !def.schema.inputs.accepts(inputs.len()) {
            return Err(def.invalid("wrong number of tensor operands"));
        }
        (def.id.binding().execute_fn)(def, inputs, params, rng)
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

// Each adapter binds a real Rust method at compile time. Arity and metadata
// have already been checked by Primitive::bind.
macro_rules! adapters {
    ($($sig:ident($($arg:ty),*) |$id:ident, $xs:ident, $params:pat_param| => ($($value:expr),*);)+) => {
        $(
            pub(crate) fn $sig<R>(
                $id: OpId,
                $xs: &[&Tensor],
                params: &OpParams,
                method: impl FnOnce($($arg),*) -> Result<R>,
            ) -> Result<R> {
                let $params = params else { return Err(invalid_params($id)) };
                method($($value),*)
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

fn normalized_axes(x: &Tensor, dims: &[isize]) -> Result<Vec<usize>> {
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
    size1(&Tensor,usize,crate::SpatialLayout) |id,x,OpParams::Size1d{size,layout}| => (x[0],*size,*layout);
    size2(&Tensor,[usize;2],crate::SpatialLayout) |id,x,OpParams::Size2d{size,layout}| => (x[0],*size,*layout);
    bilinear(&Tensor,[usize;2],bool,crate::SpatialLayout) |id,x,OpParams::Bilinear{size,align_corners,layout}| => (x[0],*size,*align_corners,*layout);
    split_sizes(&Tensor, &[usize], usize) |id, x, OpParams::SplitSizes{sizes, dim}| => (x[0], sizes, x[0].normalize_axis(*dim)?);
    move_axis(&Tensor, isize, isize) |id, x, OpParams::MoveDim{source, destination}| => (x[0], *source, *destination);
    move_axes(&Tensor, &[isize], &[isize]) |id, x, OpParams::MoveDims{source, destination}| => (x[0], source, destination);
    roll(&Tensor, i32, usize) |id, x, OpParams::Roll{shift, dim}| => (x[0], *shift, x[0].normalize_axis(*dim)?);
    roll_axes(&Tensor, &[i32], &[isize]) |id, x, OpParams::RollDims{shifts, dims}| => (x[0], shifts, dims);
    repeat_sizes(&Tensor, Shape) |id, x, OpParams::Repeats(s)| => (x[0], Shape::from(s.as_slice()));
    narrow(&Tensor, usize, usize, usize) |id, x, OpParams::Narrow{dim, start, len}| => (x[0], x[0].normalize_axis(*dim)?, *start, *len);
    unfold(&Tensor, usize, usize, usize) |id, x, OpParams::Unfold{dim, size, step}| => (x[0], x[0].normalize_axis(*dim)?, *size, *step);
    index(&Tensor, usize) |id, x, OpParams::Index(i)| => (x[0], *i);
    index_axis(&Tensor, usize, usize) |id, x, OpParams::GetOnDim{dim, index}| => (x[0], x[0].normalize_axis(*dim)?, *index);
    pair_index(&Tensor, &Tensor, usize) |id, x, OpParams::Index(i)| => (x[0], x[1], *i);
    count(&Tensor, &Tensor, usize) |id, x, OpParams::Count(n)| => (x[0], x[1], *n);
    power(&Tensor, u32) |id, x, OpParams::Power(n)| => (x[0], *n);
    offset(&Tensor, isize) |id, x, OpParams::Offset(i)| => (x[0], *i);
    diagonal(&Tensor, isize, usize, usize) |id, x, OpParams::Diagonal{offset, dim1, dim2}| => (x[0], *offset, x[0].normalize_axis(*dim1)?, x[0].normalize_axis(*dim2)?);
    grid(&[&Tensor], crate::GridIndexing) |id, x, OpParams::GridIndexing(g)| => (x, *g);
    unary(&Tensor) |id, x, OpParams::None| => (x[0]);
    binary(&Tensor, &Tensor) |id, x, OpParams::None| => (x[0], x[1]);
    insert_axis(&Tensor, usize) |id, x, OpParams::Dim(d)| => (x[0], x[0].normalize_insert_axis(*d)?);
    flatten_axis(&Tensor, usize) |id, x, OpParams::Dim(d)| => (x[0], flatten_dim(x[0], *d)?);
    axis(&Tensor, usize) |id, x, OpParams::Dim(d)| => (x[0], x[0].normalize_axis(*d)?);
    pair_axis(&Tensor, &Tensor, usize) |id, x, OpParams::Dim(d)| => (x[0], x[1], x[0].normalize_axis(*d)?);
    triple_axis(&Tensor, &Tensor, &Tensor, usize) |id, x, OpParams::Dim(d)| => (x[0], x[1], x[2], x[0].normalize_axis(*d)?);
    axis_keep(&Tensor, usize, bool) |id, x, OpParams::DimKeep{dim, keepdim}| => (x[0], x[0].normalize_axis(*dim)?, *keepdim);
    correction(&Tensor, usize, usize) |id, x, OpParams::Correction{dim, correction}| => (x[0], x[0].normalize_axis(*dim)?, *correction);
    split(&Tensor, usize, usize) |id, x, OpParams::Split{dim, size}| => (x[0], *size, x[0].normalize_axis(*dim)?);
    repeat(&Tensor, usize, usize) |id, x, OpParams::Split{dim, size}| => (x[0], x[0].normalize_axis(*dim)?, *size);
    sort(&Tensor, usize, bool) |id, x, OpParams::Sort{dim, descending}| => (x[0], x[0].normalize_axis(*dim)?, *descending);
    top_k(&Tensor, usize, usize, bool, bool) |id, x, OpParams::TopK{k, dim, largest, sorted}| => (x[0], *k, x[0].normalize_axis(*dim)?, *largest, *sorted);
    axes(&Tensor, &[usize]) |id, x, OpParams::Dims(d)| => (x[0], &normalized_axes(x[0], d)?);
    signed_axes(&Tensor, &[isize]) |id, x, OpParams::Dims(d)| => (x[0], d);
    two_axes(&Tensor, usize, usize) |id, x, OpParams::Dims(d)| => (x[0], x[0].normalize_axis(axis_at(id, d, 0)?)?, x[0].normalize_axis(axis_at(id, d, 1)?)?);
    flatten_axes(&Tensor, usize, usize) |id, x, OpParams::Dims(d)| => (x[0], flatten_dim(x[0], axis_at(id, d, 0)?)?, flatten_dim(x[0], axis_at(id, d, 1)?)?);
    infer_shape(&Tensor, &[i128]) |id, x, OpParams::Shape(s)| => (x[0], s);
    shape(&Tensor, Vec<usize>) |id, x, OpParams::Shape(s)| => (x[0], concrete_dims(id, s)?);
    cast(&Tensor, DType) |id, x, OpParams::DType(t)| => (x[0], *t);
    slice(&Tensor, &[TensorIndex]) |id, x, OpParams::Slice(s)| => (x[0], s);
    einsum(&str, &[&Tensor]) |id, x, OpParams::Equation(e)| => (e, x);
}

pub(crate) fn optional_axis<R>(
    id: OpId,
    x: &[&Tensor],
    p: &OpParams,
    method: fn(&Tensor, Option<isize>) -> Result<R>,
) -> Result<R> {
    let dim = match p {
        OpParams::None => None,
        OpParams::Dim(d) => Some(*d),
        _ => return Err(invalid_params(id)),
    };
    method(x[0], dim)
}

macro_rules! bind {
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
    (@composite Tensor $id:ident $method:ident random_method) => {
        $crate::tensor::ops::execute::Binding::shared(None, |def, xs, p, rng| {
            def.run_random(xs, p, rng, |_, stream| {
                if !matches!(p, $crate::OpParams::None) {
                    return Err($crate::tensor::ops::execute::invalid_params(def.id));
                }
                $crate::Tensor::$method(xs[0], stream).map(Into::into)
            })
        })
    };
    ($id:ident,$method:ident,$rule:ident,random) => {
        $crate::tensor::ops::execute::Binding::shared(Some($crate::KernelSignature::Factory), |def, xs, p, rng| {
            def.run_random(xs, p, rng, |expected, stream| {
                $crate::tensor::ops::special::random::<super::markers::$id>(
                    &expected.tensors[0].device, xs, p, stream
                ).map(Into::into)
            })
        })
    };
    ($id:ident,$method:ident,$rule:ident,exclusive $(($policy:ident))?) => {
        $crate::tensor::ops::execute::Binding::exclusive(
            $crate::ExclusiveTensor::execute_mutation::<super::markers::$id>
        )
    };
    ($id:ident,$method:ident,$rule:ident,Factory) => {
        $crate::tensor::ops::execute::bind!(@kernel Factory, |def, xs, p| {
            def.checked(xs, p, |expected| {
                $crate::tensor::ops::special::factory::<super::markers::$id>(
                    &expected.tensors[0].device, xs, p
                ).map(Into::into)
            })
        })
    };
    (@composite Tensor $id:ident $method:ident advanced) => {
        $crate::tensor::ops::execute::bind!(@composite_call |xs, p| $crate::tensor::ops::stateful::advanced(xs, p))
    };
    ($id:ident,$method:ident,join,Join) => {
        $crate::tensor::ops::execute::bind!(@kernel Join, |def, xs, p| {
            let $crate::OpParams::Dim(dim) = p else {
                return Err($crate::tensor::ops::execute::invalid_params(def.id));
            };
            $crate::tensor::ops::special::join::<super::markers::$id>(xs, *dim).map(Into::into)
        })
    };
    ($id:ident,$method:ident,$rule:ident,Typed($kind:ident) [$($param:ident),*]) => {
        $crate::tensor::ops::execute::bind!(@kernel $kind, |def, xs, p| {
            let inputs = xs.try_into().map_err(|_| $crate::tensor::ops::execute::invalid_params(def.id))?;
            let params = $crate::tensor::ops::execute::bind!(@params $kind [$($param),*] def xs p);
            $crate::tensor::ops::typed::execute::<super::markers::$id>(inputs, params).map(Into::into)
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
    (@params Point [$key:ident] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Scalar(v) = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        *v
    }};
    (@params Reduction [dims] $def:ident $xs:ident $p:ident) => {{
        let $crate::OpParams::Dims(dims) = $p else {
            return Err($crate::tensor::ops::execute::invalid_params($def.id));
        };
        dims.as_slice()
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
        (*dim,*correction)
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
        *dim
    }};
    ($id:ident,$method:ident,$rule:ident,Output) => {
        $crate::tensor::ops::execute::bind!(@kernel Structured, |def, xs, p| {
            $crate::tensor::ops::special::output::<super::markers::$id>(xs, p).map(Into::into)
        })
    };
    ($id:ident,$method:ident,$rule:ident,Structured) => {
        $crate::tensor::ops::execute::bind!($id, $method, $rule, Output)
    };
    (@composite Tensor $id:ident $method:ident scalar) => {
        $crate::tensor::ops::execute::bind!(@composite_call |xs, p| {
            let $crate::OpParams::Scalar(s) = p else {
                return Err($crate::tensor::ops::execute::invalid_params(
                    $crate::OpId::$id,
                ));
            };
            $crate::tensor::ops::with_op_scalar!(*s, |v| xs[0].$method(v)).map(Into::into)
        })
    };
    (@composite Tensor $id:ident $method:ident clamp) => {
        $crate::tensor::ops::execute::bind!(@composite_call |xs, p| {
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
                        return xs[0].$method(lo, hi).map(Into::into);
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
    (@composite $output:ident $id:ident $method:ident $sig:ident) => {
        $crate::tensor::ops::execute::bind!(@composite_call |inputs, params| {
            let result: $crate::tensor::ops::execute::bind!(@result $output) =
                $crate::tensor::ops::execute::$sig($crate::OpId::$id, inputs, params, $crate::Tensor::$method)?;
            Ok(result.into())
        })
    };
    (@view $output:ident $id:ident $method:ident $sig:ident) => {
        $crate::tensor::ops::execute::Binding::shared(None, |def, inputs, params, rng| {
            def.reject_generator(rng)?;
            def.checked(inputs, params, |_| {
                let result: $crate::tensor::ops::execute::bind!(@result $output) =
                    $crate::tensor::ops::execute::$sig($crate::OpId::$id, inputs, params, $crate::Tensor::$method)?;
                $crate::tensor::ops::special::view(def.id, inputs, result)
            })
        })
    };
}
pub(crate) use bind;
