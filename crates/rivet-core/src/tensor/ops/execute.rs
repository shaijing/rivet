//! Registry-driven execution. Inference and result checking happen once per
//! dynamic call. Direct typed calls can use the same kernel without building
//! a vector of metadata.
use super::{OpDef, OpId, OpOutput, OpParams, OutputSpec};
use crate::backend::{KernelArgs, KernelExecutor};
use crate::{DType, Error, Result, Shape, Tensor, TensorIndex};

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

#[derive(Clone, Copy, Debug)]
pub(crate) enum Executor {
    Factory,
    Random,
    Exclusive,
    Structured,
    Join,
    Planned,
    Axis,
    Reduction,
    Native(fn(&[&Tensor]) -> Result<(Shape, DType)>),
    Method(fn(&[&Tensor], &OpParams) -> Result<OpResult>),
}

impl OpDef {
    /// Whether this operation has a shared-input apply signature.
    pub const fn can_apply(&self) -> bool {
        !matches!(self.executor, None | Some(Executor::Exclusive))
    }

    /// Whether this operation requires exclusive storage access.
    pub const fn can_apply_exclusive(&self) -> bool {
        matches!(self.executor, Some(Executor::Exclusive))
    }

    pub(crate) const fn accepts_signature(&self, signature: crate::KernelSignature) -> bool {
        use crate::KernelSignature as S;
        match self.executor {
            Some(Executor::Native(_)) => matches!(signature, S::Point),
            Some(Executor::Planned) => matches!(signature, S::Point),
            Some(Executor::Axis) => matches!(signature, S::Axis),
            Some(Executor::Reduction) => matches!(signature, S::Reduction),
            Some(Executor::Structured) => matches!(signature, S::Structured),
            Some(Executor::Join) => matches!(signature, S::Join),
            Some(Executor::Exclusive) => matches!(signature, S::Exclusive),
            Some(Executor::Factory | Executor::Random) if self.uses_kernel_dispatch() => {
                matches!(signature, S::Factory)
            }
            _ => matches!(signature, S::Typed),
        }
    }

    /// Whether generic execution dispatches directly to a backend kernel.
    pub const fn uses_kernel_dispatch(&self) -> bool {
        matches!(
            self.executor,
            Some(
                Executor::Native(_)
                    | Executor::Join
                    | Executor::Structured
                    | Executor::Planned
                    | Executor::Axis
                    | Executor::Reduction
                    | Executor::Exclusive
                    | Executor::Factory
            )
        ) || matches!(
            (self.executor, self.kind),
            (Some(Executor::Random), super::OpKind::Factory)
        )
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
        let invalid = |reason| Error::InvalidArgument {
            op: def.name,
            reason,
        };
        let executor = def
            .executor
            .ok_or_else(|| invalid("operation has no apply signature"))?;
        if !def.schema.inputs.accepts(inputs.len()) {
            return Err(invalid("wrong number of tensor operands"));
        }
        if rng.is_some() && !matches!(executor, Executor::Random) {
            return Err(invalid("unexpected generator"));
        }
        match executor {
            Executor::Join => {
                let OpParams::Dim(dim) = params else {
                    return Err(invalid_params(def.id));
                };
                let (shape, axis) = super::infer::join_plan(
                    def.id,
                    *dim,
                    inputs.iter().map(|x| (x.dims(), x.dtype(), x.device())),
                )?;
                let kernel = inputs[0]
                    .device()
                    .execution_kernel(def.id)
                    .ok_or_else(|| invalid("missing join kernel"))?;
                return kernel.dispatch_join(inputs, shape, axis).map(Into::into);
            }
            Executor::Exclusive => return Err(invalid("requires exclusive tensor access")),
            Executor::Factory | Executor::Random => {}
            Executor::Native(infer) => {
                def.check_params(params, inputs[0])?;
                let (shape, dtype) = infer(inputs)?;
                return def.dispatch(inputs, shape, dtype, KernelArgs::Point(params));
            }
            Executor::Reduction => {
                let x = inputs[0];
                def.check_params(params, x)?;
                let plan = super::infer::reduction_plan(def.id, x.dims(), &params.infer_options())?;
                if plan.axes.is_empty()
                    && matches!(
                        def.id,
                        OpId::SumDims
                            | OpId::MinDims
                            | OpId::MaxDims
                            | OpId::ProdDims
                            | OpId::ProdAll
                            | OpId::MeanDims
                            | OpId::LogSumExp
                            | OpId::LogSumExpDims
                            | OpId::LogSumExpKeepdim
                    )
                {
                    return Ok(x.clone().into());
                }
                let dtype = super::infer::reduction_dtype(def.id, x.dtype());
                return def.dispatch(inputs, plan.shape.clone(), dtype, KernelArgs::Reduce(&plan));
            }
            Executor::Planned | Executor::Axis => {
                let x = inputs[0];
                def.check_params(params, x)?;
                let specs: Vec<_> = inputs.iter().map(|t| t.spec()).collect();
                let expected = def.infer(&specs, &params.infer_options())?;
                let output = expected.tensors[0]
                    .concrete()
                    .ok_or_else(|| invalid("expected concrete shape"))?;
                if def.id == OpId::Cumsum && x.rank() == 0 {
                    return Ok(x.clone().into());
                }
                let args = match (executor, params) {
                    (Executor::Axis, OpParams::Dim(i)) => KernelArgs::Axis(x.normalize_axis(*i)?),
                    (Executor::Axis, _) => return Err(invalid_params(def.id)),
                    _ => KernelArgs::Point(params),
                };
                let result = def.dispatch(inputs, output.shape, output.dtype, args)?;
                if !result.matches(&expected) {
                    return Err(invalid("execution result disagrees with inferred output"));
                }
                return Ok(result);
            }
            Executor::Structured | Executor::Method(_) => {}
        }
        let specs: Vec<_> = inputs.iter().map(|t| t.spec()).collect();
        let expected = def.infer(&specs, &params.infer_options())?;
        let result = if matches!(executor, Executor::Factory | Executor::Random) {
            let mut local;
            let stream = if matches!(executor, Executor::Random) && rng.is_none() {
                local = crate::Generator::from_entropy()?;
                Some(&mut local)
            } else {
                rng
            };
            if def.id == OpId::Categorical {
                if !matches!(params, OpParams::None) {
                    return Err(invalid_params(def.id));
                }
                inputs[0]
                    .categorical(stream.ok_or_else(|| invalid("missing generator"))?)?
                    .into()
            } else {
                let device = &expected.tensors[0].device;
                let kernel = device
                    .execution_kernel(def.id)
                    .ok_or_else(|| invalid("missing factory kernel"))?;
                kernel.dispatch_factory(inputs, params, stream)?.into()
            }
        } else if let Executor::Method(method) = executor {
            method(inputs, params)?
        } else {
            let kernel = inputs[0]
                .device()
                .execution_kernel(def.id)
                .ok_or_else(|| invalid("missing kernel"))?;
            kernel.dispatch_structured(inputs, params, &expected)?
        };
        if !result.matches(&expected) {
            return Err(invalid("execution result disagrees with inferred output"));
        }
        Ok(result)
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

    // Only broadcasting needs temporary layouts. Reduction operands retain
    // their input layout even when the output has a different rank.
    fn dispatch(
        &self,
        inputs: &[&Tensor],
        shape: Shape,
        dtype: DType,
        args: KernelArgs<'_>,
    ) -> Result<OpResult> {
        let invalid = || Error::UnsupportedBackendOperation { op: self.name };
        let x = inputs[0];
        let kernel = x.device().execution_kernel(self.id).ok_or_else(invalid)?;
        if !kernel.supports(x.dtype()) {
            return Err(Error::UnsupportedDTypeForOp {
                op: self.name,
                dtype: x.dtype(),
            });
        }
        if x.elem_count() == 0 && matches!(self.id, OpId::Affine | OpId::Elu | OpId::Powf) {
            return Ok(x.clone().into());
        }
        let (values, other) = match inputs {
            [x] => kernel.dispatch(&[(x.storage(), x.layout())], args)?,
            [x, y] if x.shape() == y.shape() => kernel.dispatch(
                &[(x.storage(), x.layout()), (y.storage(), y.layout())],
                args,
            )?,
            [x, y] => {
                let left = x.layout().broadcast_as(&shape)?;
                let right = y.layout().broadcast_as(&shape)?;
                kernel.dispatch(&[(x.storage(), &left), (y.storage(), &right)], args)?
            }
            [x, y, z] => {
                let a = x.layout().broadcast_as(&shape)?;
                let b = y.layout().broadcast_as(&shape)?;
                let c = z.layout().broadcast_as(&shape)?;
                kernel.dispatch(
                    &[(x.storage(), &a), (y.storage(), &b), (z.storage(), &c)],
                    args,
                )?
            }
            _ => return Err(invalid()),
        };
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
                let expected = if matches!(self.id, OpId::Cummin | OpId::Cummax) {
                    DType::I64
                } else {
                    dtype
                };
                if second.dtype() != expected {
                    return Err(Error::UnexpectedDType {
                        expected,
                        actual: second.dtype(),
                    });
                }
                Ok(OpResult::Pair(
                    Tensor::from_exact_owned_storage(values, shape.clone())?,
                    Tensor::from_exact_owned_storage(second, shape)?,
                ))
            }
            _ => Err(invalid()),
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

    pub(super) fn apply_tensor(id: OpId, inputs: &[&Tensor]) -> Result<Self> {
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

fn normalize_dim(id: OpId, x: &Tensor, dim: isize) -> Result<usize> {
    if x.rank() == 0 && matches!(id, OpId::FlattenFrom | OpId::FlattenTo) {
        return Ok(0);
    }
    if id == OpId::Unsqueeze {
        x.normalize_insert_axis(dim)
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

fn axis_at(id: OpId, x: &Tensor, dims: &[isize], i: usize) -> Result<usize> {
    let [a, b] = dims else {
        return Err(invalid_params(id));
    };
    if id == OpId::Flatten && x.rank() == 0 {
        return Ok(0);
    }
    x.normalize_axis(if i == 0 { *a } else { *b })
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
    axis(&Tensor, usize) |id, x, OpParams::Dim(d)| => (x[0], normalize_dim(id, x[0], *d)?);
    pair_axis(&Tensor, &Tensor, usize) |id, x, OpParams::Dim(d)| => (x[0], x[1], normalize_dim(id, x[0], *d)?);
    triple_axis(&Tensor, &Tensor, &Tensor, usize) |id, x, OpParams::Dim(d)| => (x[0], x[1], x[2], normalize_dim(id, x[0], *d)?);
    axis_keep(&Tensor, usize, bool) |id, x, OpParams::DimKeep{dim, keepdim}| => (x[0], normalize_dim(id, x[0], *dim)?, *keepdim);
    correction(&Tensor, usize, usize) |id, x, OpParams::Correction{dim, correction}| => (x[0], normalize_dim(id, x[0], *dim)?, *correction);
    split(&Tensor, usize, usize) |id, x, OpParams::Split{dim, size}| => (x[0], *size, normalize_dim(id, x[0], *dim)?);
    repeat(&Tensor, usize, usize) |id, x, OpParams::Split{dim, size}| => (x[0], normalize_dim(id, x[0], *dim)?, *size);
    sort(&Tensor, usize, bool) |id, x, OpParams::Sort{dim, descending}| => (x[0], normalize_dim(id, x[0], *dim)?, *descending);
    top_k(&Tensor, usize, usize, bool, bool) |id, x, OpParams::TopK{k, dim, largest, sorted}| => (x[0], *k, normalize_dim(id, x[0], *dim)?, *largest, *sorted);
    axes(&Tensor, &[usize]) |id, x, OpParams::Dims(d)| => (x[0], &normalized_axes(x[0], d)?);
    signed_axes(&Tensor, &[isize]) |id, x, OpParams::Dims(d)| => (x[0], d);
    two_axes(&Tensor, usize, usize) |id, x, OpParams::Dims(d)| => (x[0], axis_at(id, x[0], d, 0)?, axis_at(id, x[0], d, 1)?);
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

macro_rules! executor {
    ($id:ident,$method:ident,$rule:ident,random) => {
        Some($crate::tensor::ops::execute::Executor::Random)
    };
    ($id:ident,$method:ident,$rule:ident,exclusive) => {
        Some($crate::tensor::ops::execute::Executor::Exclusive)
    };
    ($id:ident,$method:ident,$rule:ident,Factory) => {
        Some($crate::tensor::ops::execute::Executor::Factory)
    };
    ($id:ident,$method:ident,$rule:ident,advanced) => {
        Some($crate::tensor::ops::execute::Executor::Method(
            $crate::tensor::ops::stateful::advanced,
        ))
    };
    ($id:ident,$method:ident,$rule:ident) => {
        None
    };
    ($id:ident,$method:ident,join,Join) => {
        Some($crate::tensor::ops::execute::Executor::Join)
    };
    ($id:ident,$method:ident,$rule:ident,Structured) => {
        Some($crate::tensor::ops::execute::Executor::Structured)
    };
    ($id:ident,$method:ident,$rule:ident,Axis) => {
        Some($crate::tensor::ops::execute::Executor::Axis)
    };
    ($id:ident,$method:ident,reduce,Planned) => {
        Some($crate::tensor::ops::execute::Executor::Reduction)
    };
    ($id:ident,$method:ident,$rule:ident,Planned) => {
        Some($crate::tensor::ops::execute::Executor::Planned)
    };
    ($id:ident,$method:ident,$rule:ident,scalar) => {
        Some($crate::tensor::ops::execute::Executor::Method(|xs, p| {
            let $crate::OpParams::Scalar(s) = p else {
                return Err($crate::tensor::ops::execute::invalid_params(
                    $crate::OpId::$id,
                ));
            };
            $crate::tensor::ops::with_op_scalar!(*s, |v| xs[0].$method(v)).map(Into::into)
        }))
    };
    ($id:ident,$method:ident,$rule:ident,clamp) => {
        Some($crate::tensor::ops::execute::Executor::Method(|xs, p| {
            let $crate::OpParams::Clamp { min, max } = p else {
                return Err($crate::tensor::ops::execute::invalid_params(
                    $crate::OpId::$id,
                ));
            };
            let lo = $crate::Tensor::apply_one(
                $crate::OpId::MaximumScalar,
                xs,
                &$crate::OpParams::Scalar(*min),
            )?;
            $crate::Tensor::apply_one(
                $crate::OpId::MinimumScalar,
                &[&lo],
                &$crate::OpParams::Scalar(*max),
            )
            .map(Into::into)
        }))
    };
    ($id:ident,$method:ident,$rule:ident,Native) => {
        Some($crate::tensor::ops::execute::Executor::Native(
            $crate::tensor::ops::infer::fixed::$rule,
        ))
    };
    ($id:ident,$method:ident,$rule:ident,$sig:ident) => {
        Some($crate::tensor::ops::execute::Executor::Method(
            |inputs, params| {
                $crate::tensor::ops::execute::$sig(
                    $crate::OpId::$id,
                    inputs,
                    params,
                    $crate::Tensor::$method,
                )
            },
        ))
    };
}
pub(crate) use executor;
