//! Primitive contracts for the tensor IR. Abstract evaluation never reads
//! tensor storage or allocates a result buffer. Concrete execution uses the
//! same differentiable Tensor operations as ordinary eager programs.
use super::{IndexAction, RandomDraw, TensorSpec};
use crate::{DType, Device, Error, Layout, Result, Shape, Tensor};

macro_rules! primitives {
    ($( $(#[$doc:meta])* $family:ident $variant:ident $(($($field:ty),+))? $(kinds $kinds:tt)? arity $arity:expr; )+) => {
        /// Tensor primitives. Binary arithmetic broadcasts from the
        /// right. Reduction axes are zero-based, distinct and unsigned. An empty
        /// axis list retains the input, including for a scalar.
        #[derive(Clone, Debug)]
        pub enum Primitive {
            $( $(#[$doc])* $variant $(($($field),+))?, )+
        }
    }
}
crate::ops::primitive_declarations!(primitives);

impl Primitive {
    /// Staged predicates are numeric 0/1 values with stopped tangents.
    pub(super) fn predicate(
        kind: crate::OpKind,
        lhs: &Tensor,
        rhs: &Tensor,
        shape: &Shape,
    ) -> Result<Tensor> {
        use crate::OpKind;
        let a = lhs.detach().broadcast_as(shape)?;
        let b = rhs.detach().broadcast_as(shape)?;
        match kind {
            OpKind::Less => a.lt(&b),
            OpKind::Eq => a.eq(&b),
            OpKind::Ne => a.ne(&b),
            OpKind::Ge => a.ge(&b),
            OpKind::Le => a.le(&b),
            _ => unreachable!("expected comparison"),
        }?
        .to_dtype(lhs.dtype())
    }
    pub(super) fn select(mask: &Tensor, yes: &Tensor, no: &Tensor) -> Result<Tensor> {
        let mask = mask.detach();
        let zero = Tensor::zeros((), mask.dtype(), mask.device())?.broadcast_as(mask.shape())?;
        mask.ne(&zero)?.where_cond(yes, no)
    }
    fn check_arity(&self, count: usize) -> Result<()> {
        let expected = self.arity();
        if count != expected {
            return Err(Error::InvalidArgument {
                op: self.name(),
                reason: match expected {
                    0 => "expected no input tensors",
                    1 => "expected one input tensor",
                    _ => "expected two input tensors",
                },
            });
        }
        Ok(())
    }

    fn check_type(&self, dtype: DType, device: &Device) -> Result<()> {
        if device.is_cuda()
            && !matches!(
                self,
                Self::DeviceCopy(_)
                    | Self::Constant(_)
                    | Self::Special(_)
                    | Self::Index(_)
                    | Self::IndexedAdd(_)
                    | Self::Floor
                    | Self::Copy
                    | Self::Contiguous
                    | Self::ForceContiguous
                    | Self::Sin
                    | Self::Log1p
                    | Self::Expm1
                    | Self::Asin
                    | Self::Acos
                    | Self::Atan
                    | Self::Sinh
                    | Self::Cosh
                    | Self::Asinh
                    | Self::Acosh
                    | Self::Atanh
                    | Self::Deg2Rad
                    | Self::Rad2Deg
                    | Self::Softplus
                    | Self::Cos
                    | Self::Tanh
                    | Self::Sigmoid
                    | Self::Atan2
                    | Self::Hypot
                    | Self::Minimum
                    | Self::Maximum
                    | Self::Abs
                    | Self::WhereCond
                    | Self::Less
                    | Self::Eq
                    | Self::Ne
                    | Self::Le
                    | Self::Ge
                    | Self::Pow
                    | Self::Powf(_)
                    | Self::Add
                    | Self::Sub
                    | Self::Mul
                    | Self::Div
                    | Self::Matmul
                    | Self::Neg
                    | Self::Exp
                    | Self::Log
                    | Self::Sqrt
                    | Self::Sum(..)
                    | Self::Mean(..)
                    | Self::Min(..)
                    | Self::Max(..)
                    | Self::Reshape(_)
                    | Self::Permute(_)
                    | Self::Broadcast(_)
                    | Self::Cast(_)
                    | Self::StopGradient
            )
        {
            return Err(Error::UnsupportedBackendOperation { op: self.name() });
        }
        if device.is_cuda() && !matches!(dtype, DType::F32 | DType::F64) {
            return Err(Error::UnsupportedDTypeForOp {
                op: self.name(),
                dtype,
            });
        }
        self.check_numeric(dtype)
    }

    fn check_constant(&self, t: &Tensor) -> Result<()> {
        self.check_type(t.dtype(), t.device())?;
        check_extent(t.shape(), t.dtype())?;
        if t.requires_grad() {
            return Err(Error::InvalidArgument {
                op: self.name(),
                reason: "tracked constants require an explicit input or detach()",
            });
        }
        Ok(())
    }

    /// Validate the input signatures and infer the result using only metadata.
    pub fn infer(&self, inputs: &[&TensorSpec]) -> Result<TensorSpec> {
        self.check_arity(inputs.len())?;
        for input in inputs {
            self.check_type(input.dtype, &input.device)?;
            check_extent(&input.shape, input.dtype)?;
            if !input.device.same_device(&inputs[0].device) {
                return Err(Error::DeviceMismatch);
            }
            if !matches!(self, Self::Loop(_) | Self::Branch(_) | Self::Custom(_))
                && input.dtype != inputs[0].dtype
            {
                return Err(Error::DTypeMismatch {
                    lhs: inputs[0].dtype,
                    rhs: input.dtype,
                });
            }
        }
        use super::AbstractEvalRule as A;
        let shape = match self.rule().abstract_eval {
            A::Preserve => inputs[0].shape.clone(),
            A::Binary => inputs[0]
                .shape
                .broadcast_shape_binary_op(&inputs[1].shape)?,
            A::Matrix => matmul_shape(&inputs[0].shape, &inputs[1].shape)?,
            A::Specific => match self {
                Self::DeviceCopy(d) => {
                    return TensorSpec::new(&inputs[0].shape, inputs[0].dtype, d.clone());
                }
                Self::Factor(f) => f.output(inputs[0])?,
                Self::FactorJvp(f) | Self::FactorVjp(f) => {
                    let out = f.output(inputs[0])?;
                    let reverse = matches!(self, Self::FactorVjp(_));
                    let (from, to) = if reverse {
                        (&out, &inputs[0].shape)
                    } else {
                        (&inputs[0].shape, &out)
                    };
                    if &inputs[1].shape != from {
                        return Err(super::invalid("invalid matrix derivative direction"));
                    }
                    to.clone()
                }
                Self::WhereCond => inputs[0]
                    .shape
                    .broadcast_shape_binary_op(&inputs[1].shape)?
                    .broadcast_shape_binary_op(&inputs[2].shape)?,
                Self::LoopGuard => return Ok(inputs[1].clone()),
                Self::Custom(c) => return c.infer(inputs),
                Self::Remat(p) => return p.remat_output(inputs[0]),
                Self::Loop(l) => return l.infer(inputs),
                Self::Branch(b) => return b.infer(inputs),
                Self::Cast(dtype) => {
                    self.check_type(*dtype, &inputs[0].device)?;
                    return TensorSpec::new(&inputs[0].shape, *dtype, inputs[0].device.clone());
                }
                Self::Constant(t) => {
                    self.check_constant(t)?;
                    return Ok(TensorSpec::of(t));
                }
                Self::Random(draw) => {
                    let spec = draw.spec();
                    self.check_type(spec.dtype, &spec.device)?;
                    check_extent(&spec.shape, spec.dtype)?;
                    return Ok(spec.clone());
                }
                Self::Scalar(_, dtype) => {
                    self.check_type(*dtype, &Device::Cpu)?;
                    return TensorSpec::new((), *dtype, Device::Cpu);
                }
                Self::Index(action) => return action.infer(inputs[0]),
                Self::IndexedAdd(action) => return action.infer_add(inputs[0], inputs[1]),

                Self::Sum(axes, keep)
                | Self::Mean(axes, keep)
                | Self::Min(axes, keep)
                | Self::Max(axes, keep) => {
                    reduction_shape(&inputs[0].shape, axes, *keep, self.name())?
                }
                Self::Reshape(target) => {
                    let from = &inputs[0].shape;
                    if from.elem_count() != target.checked_elem_count()? {
                        return Err(Error::InvalidReshape {
                            from: from.dims().to_vec(),
                            to: target.dims().to_vec(),
                        });
                    }
                    target.clone()
                }
                Self::Permute(order) => Layout::contiguous(&inputs[0].shape)
                    .permute(order)?
                    .shape()
                    .clone(),
                Self::Broadcast(target) => {
                    Layout::contiguous(&inputs[0].shape).broadcast_as(target)?;
                    target.clone()
                }
                _ => return Err(super::invalid("missing abstract evaluation rule")),
            },
        };
        TensorSpec::new(shape, inputs[0].dtype, inputs[0].device.clone())
    }

    /// Execute one primitive, preserving outer transform dependencies except
    /// at an explicit [Self::StopGradient] boundary.
    pub fn execute(&self, inputs: &[&Tensor]) -> Result<Tensor> {
        self.check_arity(inputs.len())?;
        for input in inputs {
            self.check_type(input.dtype(), input.device())?;
        }
        match self {
            Self::Custom(c) => c.execute(inputs),
            Self::Remat(p) => {
                p.remat_output(&TensorSpec::of(inputs[0]))?;
                let body = p.clone();
                crate::autograd::checkpoint(
                    move |x| Ok(body.run(std::slice::from_ref(x))?.remove(0)),
                    inputs[0],
                )
            }
            Self::Loop(l) => l.execute(inputs),
            Self::Branch(b) => b.execute(inputs),
            Self::Constant(t) => {
                self.check_constant(t)?;
                Ok(t.clone())
            }
            Self::Random(draw) => {
                self.infer(&[])?;
                draw.materialize()
            }
            Self::Scalar(value, dtype) => {
                self.check_type(*dtype, &Device::Cpu)?;
                if *dtype == DType::F32 {
                    Tensor::full(*value as f32, (), &Device::Cpu)
                } else {
                    Tensor::full(*value, (), &Device::Cpu)?.to_dtype(*dtype)
                }
            }
            Self::LoopGuard => super::loops::guard(inputs[0], inputs[1]),
            Self::LoopIndex => super::loops::check_index(inputs[0]),
            Self::Less | Self::Eq | Self::Ne | Self::Le | Self::Ge => {
                let shape = inputs[0]
                    .shape()
                    .broadcast_shape_binary_op(inputs[1].shape())?;
                Self::predicate(self.kind(), inputs[0], inputs[1], &shape)
            }
            Self::Add => inputs[0].broadcast_add(inputs[1]),
            Self::Sub => inputs[0].broadcast_sub(inputs[1]),
            Self::Mul => inputs[0].broadcast_mul(inputs[1]),
            Self::Div => inputs[0].broadcast_div(inputs[1]),
            Self::Pow => inputs[0].broadcast_pow(inputs[1]),
            Self::Atan2 => inputs[0].atan2(inputs[1]),
            Self::Hypot => inputs[0].hypot(inputs[1]),
            Self::WhereCond => Self::select(inputs[0], inputs[1], inputs[2]),
            Self::Abs => inputs[0].abs(),
            Self::Minimum => inputs[0].broadcast_minimum(inputs[1]),
            Self::Maximum => inputs[0].broadcast_maximum(inputs[1]),
            Self::Index(action) => action.execute(inputs[0]),
            Self::IndexedAdd(action) => action.execute_add(inputs[0], inputs[1]),
            Self::Matmul => inputs[0].broadcast_matmul(inputs[1]),
            Self::Neg => inputs[0].neg(),
            Self::Log1p => inputs[0].log1p(),
            Self::Expm1 => inputs[0].expm1(),
            Self::Asin => inputs[0].asin(),
            Self::Acos => inputs[0].acos(),
            Self::Atan => inputs[0].atan(),
            Self::Sinh => inputs[0].sinh(),
            Self::Cosh => inputs[0].cosh(),
            Self::Asinh => inputs[0].asinh(),
            Self::Acosh => inputs[0].acosh(),
            Self::Atanh => inputs[0].atanh(),
            Self::Deg2Rad => inputs[0].deg2rad(),
            Self::Rad2Deg => inputs[0].rad2deg(),
            Self::Softplus => inputs[0].softplus(),
            Self::Floor => inputs[0].floor(),
            Self::Copy => inputs[0].copy(),
            Self::Contiguous => inputs[0].contiguous(),
            Self::ForceContiguous => inputs[0].force_contiguous(),
            Self::DeviceCopy(d) => inputs[0].copy_to(d),
            Self::Factor(f) => f.evaluate(inputs[0]),
            Self::FactorJvp(f) => f.derivative(inputs[0], inputs[1], false),
            Self::FactorVjp(f) => f.derivative(inputs[0], inputs[1], true),
            Self::Sin => inputs[0].sin(),
            Self::Cos => inputs[0].cos(),
            Self::Exp => inputs[0].exp(),
            Self::Log => inputs[0].log(),
            Self::Tanh => inputs[0].tanh(),
            Self::Sqrt => inputs[0].sqrt(),
            Self::Sigmoid => inputs[0].sigmoid(),
            Self::Special(op) => inputs[0].special(*op),
            Self::Powf(exponent) => inputs[0].powf(*exponent),
            Self::Min(axes, keep) | Self::Max(axes, keep) => {
                let axes = axes
                    .iter()
                    .map(|&d| {
                        isize::try_from(d).map_err(|_| Error::InvalidDim {
                            dim: d,
                            rank: inputs[0].rank(),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                if matches!(self, Self::Min(..)) {
                    inputs[0].min_dims(&axes, *keep)
                } else {
                    inputs[0].max_dims(&axes, *keep)
                }
            }
            Self::Sum(axes, keep) | Self::Mean(axes, keep) => {
                let x = inputs[0];
                // Single-axis kernels accept the original unsigned axis.
                if let [axis] = axes.as_slice() {
                    return match (self, *keep) {
                        (Self::Mean(..), true) => x.mean_keepdim(*axis),
                        (Self::Mean(..), false) => x.mean(*axis),
                        (_, true) => x.sum_keepdim(*axis),
                        (_, false) => x.sum(*axis),
                    };
                }
                // Avoid reinterpreting an oversized unsigned axis as a
                // negative, right-relative axis in the signed Tensor API.
                let axes = axes
                    .iter()
                    .map(|&dim| {
                        isize::try_from(dim).map_err(|_| Error::InvalidDim {
                            dim,
                            rank: x.rank(),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                if matches!(self, Self::Mean(..)) {
                    x.mean_dims(&axes, *keep)
                } else {
                    x.sum_dims(&axes, *keep)
                }
            }
            Self::Reshape(shape) => inputs[0].reshape(shape),
            Self::Permute(order) => inputs[0].permute(order),
            Self::Broadcast(shape) => {
                check_extent(shape, inputs[0].dtype())?;
                inputs[0].broadcast_as(shape)
            }
            Self::Cast(dtype) => {
                self.check_type(*dtype, inputs[0].device())?;
                inputs[0].to_dtype(*dtype)
            }
            Self::StopGradient => Ok(inputs[0].detach()),
        }
    }
}

// A broadcast can occupy a single storage element yet exceed the byte
// range of an abstract value. Validate it before any data-dependent work.
fn check_extent(shape: &Shape, dtype: DType) -> Result<()> {
    shape
        .checked_elem_count()?
        .checked_mul(dtype.size_in_bytes())
        .ok_or(Error::ShapeElementCountOverflow)?;
    Ok(())
}

fn reduction_shape(input: &Shape, axes: &[usize], keep: bool, op: &'static str) -> Result<Shape> {
    let rank = input.rank();
    let mut selected = vec![false; rank];
    for &dim in axes {
        let flag = selected
            .get_mut(dim)
            .ok_or(Error::InvalidDim { dim, rank })?;
        if *flag {
            return Err(Error::DuplicateAxis { dim });
        }
        *flag = true;
    }
    let mut shape = Vec::with_capacity(rank);
    for (dim, &size) in input.dims().iter().enumerate() {
        if selected[dim] {
            if op != "sum" && size == 0 {
                return Err(Error::EmptyReduction { op, dim });
            }
            if keep {
                shape.push(1);
            }
        } else {
            shape.push(size);
        }
    }
    Ok(shape.into())
}

fn matmul_shape(lhs: &Shape, rhs: &Shape) -> Result<Shape> {
    // A vector contributes only the contraction dimension. Broadcast
    // the batch prefixes independently of the remaining matrix axes.
    let (left, a) = lhs.dims().split_at(lhs.rank().saturating_sub(2));
    let (right, b) = rhs.dims().split_at(rhs.rank().saturating_sub(2));
    if a.is_empty() || b.is_empty() || a.last() != b.first() {
        return Err(Error::MatmulShapeMismatch {
            lhs: lhs.dims().to_vec(),
            rhs: rhs.dims().to_vec(),
        });
    }
    let mut result = Shape::from(left)
        .broadcast_shape_binary_op(&Shape::from(right))?
        .into_dims();
    if let [m, _] = a {
        result.push(*m);
    }
    if let [_, n] = b {
        result.push(*n);
    }
    Ok(result.into())
}
