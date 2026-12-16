//! Registry-driven execution. Inference and result checking happen once per
//! dynamic call. Direct typed calls can use the same kernel without building
//! a vector of metadata.
use super::{OpDef, OpId, OpOutput, OpParams, OutputSpec};
use crate::backend::{KernelExecutor, Operand};
use crate::{DType, Error, Result, Shape, Storage, Tensor, TensorIndex};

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

impl OpResult {
    fn matches(&self, spec: &OutputSpec) -> bool {
        let check = |i: usize, t: &Tensor| {
            spec.tensors.get(i).is_some_and(|s| {
                s.dtype == t.dtype()
                    && &s.device == t.device()
                    && s.shape.len() == t.rank()
                    && s.shape
                        .iter()
                        .zip(t.dims())
                        .all(|(a, &b)| a.is_none_or(|n| n == b))
            })
        };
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

type ExecuteFn = fn(&OpDef, &[&Tensor], &OpParams, Option<&mut Generator>) -> Result<OpResult>;
type ExclusiveFn = fn(&mut ExclusiveTensor, OpId, ExclusiveOperand<'_>, &OpParams) -> Result<()>;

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

    pub(crate) const EXCLUSIVE: Self = Self {
        execute_fn: |def, _, _, rng| {
            def.reject_generator(rng)?;
            Err(def.invalid("requires exclusive tensor access"))
        },
        exclusive_fn: Some(ExclusiveTensor::execute_mutation),
        signature: Some(KernelSignature::Exclusive),
    };
}

impl OpDef {
    /// Whether this operation has a shared-input apply signature.
    pub const fn can_apply(&self) -> bool {
        !self.can_apply_exclusive()
    }

    /// Whether this operation requires exclusive storage access.
    pub const fn can_apply_exclusive(&self) -> bool {
        self.binding.exclusive_fn.is_some()
    }

    pub(crate) const fn accepts_signature(&self, signature: KernelSignature) -> bool {
        match self.binding.signature {
            Some(expected) => expected as usize == signature as usize,
            None => false,
        }
    }

    /// Whether generic execution dispatches directly to a backend kernel.
    pub const fn uses_kernel_dispatch(&self) -> bool {
        self.binding.signature.is_some()
    }

    /// Validate the registered call, infer its result and execute the bound implementation.
    pub fn execute(&self, inputs: &[&Tensor], params: &OpParams) -> Result<OpResult> {
        self.execute_with_stream(inputs, params, None)
    }

    fn execute_with_stream(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        rng: Option<&mut crate::Generator>,
    ) -> Result<OpResult> {
        let def = self.id.definition();
        if !def.schema.inputs.accepts(inputs.len()) {
            return Err(def.invalid("wrong number of tensor operands"));
        }
        (def.binding.execute_fn)(def, inputs, params, rng)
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
        let specs: Vec<_> = inputs.iter().map(|t| t.spec()).collect();
        let expected = self.infer(&specs, &params.infer_options())?;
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

    pub(crate) fn run_factory(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        expected: &OutputSpec,
        rng: Option<&mut Generator>,
    ) -> Result<OpResult> {
        let kernel = expected.tensors[0]
            .device
            .execution_kernel(self.id)
            .ok_or_else(|| self.invalid("missing factory kernel"))?;
        kernel.dispatch_factory(inputs, params, rng).map(Into::into)
    }

    pub(crate) fn run_structured(&self, inputs: &[&Tensor], params: &OpParams) -> Result<OpResult> {
        self.checked(inputs, params, |expected| {
            let device = inputs
                .first()
                .map(|x| x.device())
                .unwrap_or(&crate::Device::Cpu);
            let kernel = device
                .execution_kernel(self.id)
                .ok_or_else(|| self.invalid("missing kernel"))?;
            kernel.dispatch_structured(inputs, params, expected)
        })
    }

    pub(crate) fn run_join(&self, inputs: &[&Tensor], params: &OpParams) -> Result<OpResult> {
        let OpParams::Dim(dim) = params else {
            return Err(invalid_params(self.id));
        };
        let (shape, axis) = super::infer::join_plan(
            self.id,
            *dim,
            inputs.iter().map(|x| (x.dims(), x.dtype(), x.device())),
        )?;
        let kernel = inputs[0]
            .device()
            .execution_kernel(self.id)
            .ok_or_else(|| self.invalid("missing join kernel"))?;
        kernel.dispatch_join(inputs, shape, axis).map(Into::into)
    }

    pub(crate) fn run_native<const REUSE_EMPTY: bool>(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        infer: impl FnOnce(&[&Tensor]) -> Result<(Shape, DType)>,
    ) -> Result<OpResult> {
        self.check_params(params, inputs[0])?;
        let (shape, dtype) = infer(inputs)?;
        self.point::<REUSE_EMPTY>(inputs, shape, dtype, params)
    }

    pub(crate) fn run_reduction<const EMPTY_AXES_IDENTITY: bool>(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
    ) -> Result<OpResult> {
        let x = inputs[0];
        self.check_params(params, x)?;
        let plan = super::infer::reduction_plan(self.id, x.dims(), &params.infer_options())?;
        if EMPTY_AXES_IDENTITY && plan.axes.is_empty() {
            return Ok(x.clone().into());
        }
        let dtype = super::infer::reduction_dtype(self.id, x.dtype());
        let kernel = self.storage_kernel(x)?;
        let result = kernel.dispatch_reduction((x.storage(), x.layout()), &plan)?;
        self.finish_storage(plan.shape, dtype, dtype, result)
    }

    fn with_output(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
        run: impl FnOnce(crate::TensorSpec, &OutputSpec) -> Result<OpResult>,
    ) -> Result<OpResult> {
        self.check_params(params, inputs[0])?;
        self.checked(inputs, params, |expected| {
            let output = expected.tensors[0]
                .concrete()
                .ok_or_else(|| self.invalid("expected concrete shape"))?;
            run(output, expected)
        })
    }

    pub(crate) fn run_planned(&self, inputs: &[&Tensor], params: &OpParams) -> Result<OpResult> {
        self.with_output(inputs, params, |output, _| {
            self.point::<false>(inputs, output.shape, output.dtype, params)
        })
    }

    pub(crate) fn run_axis<const SCALAR_IDENTITY: bool>(
        &self,
        inputs: &[&Tensor],
        params: &OpParams,
    ) -> Result<OpResult> {
        self.with_output(inputs, params, |output, expected| {
            let x = inputs[0];
            if SCALAR_IDENTITY && x.rank() == 0 {
                return Ok(x.clone().into());
            }
            let OpParams::Dim(i) = params else {
                return Err(invalid_params(self.id));
            };
            let axis = x.normalize_axis(*i)?;
            let kernel = self.storage_kernel(x)?;
            let values =
                self.with_operands(inputs, &output.shape, |ops| kernel.dispatch_axis(ops, axis))?;
            let aux_dtype = expected.tensors.get(1).map_or(output.dtype, |t| t.dtype);
            self.finish_storage(output.shape, output.dtype, aux_dtype, values)
        })
    }

    fn check_params(&self, params: &OpParams, x: &Tensor) -> Result<()> {
        use OpParams::*;
        match (self.schema.parameters, params) {
            ([], None)
            | (["dim"], Dim(_))
            | (["dims"], Dims(_))
            | (["dim", "correction"], Correction { .. })
            | (["dims", "keepdim"], DimsKeep { .. })
            | (["dims", "keepdim", "correction"], Stats { .. })
            | (["mul", "add"], Affine { .. })
            | (["alpha"], Alpha(_))
            | (["exponent"], Exponent(_))
            | (["negative_slope"], NegativeSlope(_))
            | (["decimals"], Decimals(_)) => Ok(()),
            (["rhs" | "scalar" | "value"], Scalar(value)) => {
                super::infer::same_dtype(x.dtype(), value.dtype())
            }
            _ => Err(invalid_params(self.id)),
        }
    }

    fn storage_kernel(&self, x: &Tensor) -> Result<impl KernelExecutor + 'static> {
        let kernel = x
            .device()
            .execution_kernel(self.id)
            .ok_or(Error::UnsupportedBackendOperation { op: self.name })?;
        if !kernel.supports(x.dtype()) {
            return Err(Error::UnsupportedDTypeForOp {
                op: self.name,
                dtype: x.dtype(),
            });
        }
        Ok(kernel)
    }

    fn point<const REUSE_EMPTY: bool>(
        &self,
        inputs: &[&Tensor],
        shape: Shape,
        dtype: DType,
        params: &OpParams,
    ) -> Result<OpResult> {
        let x = inputs[0];
        let kernel = self.storage_kernel(x)?;
        if REUSE_EMPTY && x.elem_count() == 0 {
            return Ok(x.clone().into());
        }
        let values =
            self.with_operands(inputs, &shape, |ops| kernel.dispatch_point(ops, params))?;
        self.finish_storage(shape, dtype, dtype, (values, None))
    }

    // Borrow broadcast layouts only for the duration of the typed call.
    fn with_operands<R>(
        &self,
        inputs: &[&Tensor],
        shape: &Shape,
        run: impl FnOnce(&[Operand<'_>]) -> Result<R>,
    ) -> Result<R> {
        match inputs {
            [x] => run(&[(x.storage(), x.layout())]),
            [x, y] if x.shape() == y.shape() => {
                run(&[(x.storage(), x.layout()), (y.storage(), y.layout())])
            }
            [x, y] => {
                let left = x.layout().broadcast_as(shape)?;
                let right = y.layout().broadcast_as(shape)?;
                run(&[(x.storage(), &left), (y.storage(), &right)])
            }
            [x, y, z] => {
                let a = x.layout().broadcast_as(shape)?;
                let b = y.layout().broadcast_as(shape)?;
                let c = z.layout().broadcast_as(shape)?;
                run(&[(x.storage(), &a), (y.storage(), &b), (z.storage(), &c)])
            }
            _ => Err(invalid_params(self.id)),
        }
    }

    fn finish_storage(
        &self,
        shape: Shape,
        dtype: DType,
        aux_dtype: DType,
        (values, other): (Storage, Option<Storage>),
    ) -> Result<OpResult> {
        if values.dtype() != dtype {
            return Err(Error::UnexpectedDType {
                expected: dtype,
                actual: values.dtype(),
            });
        }
        match (self.schema.output, other) {
            (OpOutput::Tensor, None) => {
                Tensor::from_exact_owned_storage(values, shape).map(Into::into)
            }
            (OpOutput::Pair, Some(second)) => {
                if second.dtype() != aux_dtype {
                    return Err(Error::UnexpectedDType {
                        expected: aux_dtype,
                        actual: second.dtype(),
                    });
                }
                Ok(OpResult::Pair(
                    Tensor::from_exact_owned_storage(values, shape.clone())?,
                    Tensor::from_exact_owned_storage(second, shape)?,
                ))
            }
            _ => Err(Error::UnsupportedBackendOperation { op: self.name }),
        }
    }
}

impl Tensor {
    /// Operations with a shared-input execution signature, in registry order.
    pub fn apply_ops() -> impl Iterator<Item = OpId> {
        OpId::ALL
            .iter()
            .copied()
            .filter(|id| id.definition().can_apply())
    }

    /// Apply a registered operation to borrowed inputs without implicit casts.
    pub fn apply(op: OpId, inputs: &[&Tensor], params: &OpParams) -> Result<OpResult> {
        op.definition().execute(inputs, params)
    }

    /// Draw from a caller-owned stream without reseeding it.
    pub fn apply_with_rng(
        op: OpId,
        inputs: &[&Tensor],
        params: &OpParams,
        rng: &mut crate::Generator,
    ) -> Result<OpResult> {
        op.definition()
            .execute_with_stream(inputs, params, Some(rng))
    }

    pub(in crate::tensor) fn apply_tensor(id: OpId, inputs: &[&Tensor]) -> Result<Self> {
        Self::apply_one(id, inputs, &OpParams::None)
    }
    pub(super) fn apply_pair(
        id: OpId,
        inputs: &[&Tensor],
        params: &OpParams,
    ) -> Result<(Self, Self)> {
        match Self::apply(id, inputs, params)? {
            OpResult::Pair(a, b) => Ok((a, b)),
            _ => Err(invalid_params(id)),
        }
    }
    pub(in crate::tensor) fn apply_one(
        id: OpId,
        inputs: &[&Tensor],
        params: &OpParams,
    ) -> Result<Self> {
        match Self::apply(id, inputs, params)? {
            OpResult::Tensor(t) => Ok(t),
            _ => Err(invalid_params(id)),
        }
    }
}

// Each adapter binds a real Rust method at compile time. Arity and metadata
// have already been checked by OpDef::execute.
macro_rules! adapters {
    ($($sig:ident($($arg:ty),*) |$id:ident, $xs:ident, $params:pat_param| => ($($value:expr),*);)+) => {
        $(
            pub(crate) fn $sig<R: Into<OpResult>>(
                $id: OpId,
                $xs: &[&Tensor],
                params: &OpParams,
                method: impl FnOnce($($arg),*) -> Result<R>,
            ) -> Result<OpResult> {
                let $params = params else { return Err(invalid_params($id)) };
                method($($value),*).map(Into::into)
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

pub(crate) fn optional_axis<R: Into<OpResult>>(
    id: OpId,
    x: &[&Tensor],
    p: &OpParams,
    method: fn(&Tensor, Option<isize>) -> Result<R>,
) -> Result<OpResult> {
    let dim = match p {
        OpParams::None => None,
        OpParams::Dim(d) => Some(*d),
        _ => return Err(invalid_params(id)),
    };
    method(x[0], dim).map(Into::into)
}

macro_rules! bind {
    (@kernel $signature:ident, |$def:ident, $xs:ident, $p:ident| $body:expr) => {
        $crate::tensor::ops::execute::Binding::shared(Some($crate::KernelSignature::$signature), |$def, $xs, $p, rng| {
            $def.reject_generator(rng)?;
            $body
        })
    };
    (@method |$xs:ident, $p:ident| $body:expr) => {
        $crate::tensor::ops::execute::Binding::shared(None, |def, $xs, $p, rng| {
            def.reject_generator(rng)?;
            def.checked($xs, $p, |_| $body)
        })
    };
    ($id:ident,$method:ident,$rule:ident,random_method) => {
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
            def.run_random(xs, p, rng, |expected, stream| def.run_factory(xs, p, expected, Some(stream)))
        })
    };
    ($id:ident,$method:ident,$rule:ident,exclusive) => {
        $crate::tensor::ops::execute::Binding::EXCLUSIVE
    };
    ($id:ident,$method:ident,$rule:ident,Factory) => {
        $crate::tensor::ops::execute::bind!(@kernel Factory, |def, xs, p| def.checked(xs, p, |expected| def.run_factory(xs, p, expected, None)))
    };
    ($id:ident,$method:ident,$rule:ident,advanced) => {
        $crate::tensor::ops::execute::bind!(@method |xs, p| $crate::tensor::ops::stateful::advanced(xs, p))
    };
    ($id:ident,$method:ident,join,Join) => {
        $crate::tensor::ops::execute::bind!(@kernel Join, |def, xs, p| def.run_join(xs, p))
    };
    ($id:ident,$method:ident,$rule:ident,Structured) => {
        $crate::tensor::ops::execute::bind!(@kernel Structured, |def, xs, p| def.run_structured(xs, p))
    };
    ($id:ident,$method:ident,$rule:ident,Axis) => {
        $crate::tensor::ops::execute::bind!(@kernel Axis, |def, xs, p| def.run_axis::<false>(xs, p))
    };
    ($id:ident,$method:ident,$rule:ident,Axis(scalar_identity)) => {
        $crate::tensor::ops::execute::bind!(@kernel Axis, |def, xs, p| def.run_axis::<true>(xs, p))
    };
    ($id:ident,$method:ident,reduce,Planned) => {
        $crate::tensor::ops::execute::bind!(@kernel Reduction, |def, xs, p| def.run_reduction::<false>(xs, p))
    };
    ($id:ident,$method:ident,reduce,Planned(empty_axes_identity)) => {
        $crate::tensor::ops::execute::bind!(@kernel Reduction, |def, xs, p| def.run_reduction::<true>(xs, p))
    };
    ($id:ident,$method:ident,$rule:ident,Planned) => {
        $crate::tensor::ops::execute::bind!(@kernel Point, |def, xs, p| def.run_planned(xs, p))
    };
    ($id:ident,$method:ident,$rule:ident,Native) => {
        $crate::tensor::ops::execute::bind!(@kernel Point, |def, xs, p| def.run_native::<false>(xs, p, $crate::tensor::ops::infer::fixed::$rule))
    };
    ($id:ident,$method:ident,$rule:ident,Native(reuse_empty)) => {
        $crate::tensor::ops::execute::bind!(@kernel Point, |def, xs, p| def.run_native::<true>(xs, p, $crate::tensor::ops::infer::fixed::$rule))
    };
    ($id:ident,$method:ident,$rule:ident,scalar) => {
        $crate::tensor::ops::execute::bind!(@method |xs, p| {
            let $crate::OpParams::Scalar(s) = p else {
                return Err($crate::tensor::ops::execute::invalid_params(
                    $crate::OpId::$id,
                ));
            };
            $crate::tensor::ops::with_op_scalar!(*s, |v| xs[0].$method(v)).map(Into::into)
        })
    };
    ($id:ident,$method:ident,$rule:ident,clamp) => {
        $crate::tensor::ops::execute::bind!(@method |xs, p| {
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
    ($id:ident,$method:ident,$rule:ident,$sig:ident) => {
        $crate::tensor::ops::execute::bind!(@method |inputs, params| {
            $crate::tensor::ops::execute::$sig(
                $crate::OpId::$id,
                inputs,
                params,
                $crate::Tensor::$method,
            )
        })
    };
}
pub(crate) use bind;
