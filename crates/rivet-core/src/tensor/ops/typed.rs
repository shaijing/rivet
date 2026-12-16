//! Static contracts for operations with a fixed number of borrowed inputs.
use super::infer;
use crate::{CpuDevice, DType, Device, Error, OpId, Result, Tensor};

pub(crate) trait TensorOp: Sized {
    const ID: OpId;
    const SIGNATURE: crate::KernelSignature;
    const BROADCAST: bool = false;
    const MIXED_INPUTS: bool = false;
    const REUSE_EMPTY: bool = false;
    fn identity(_: &Self::Inputs<'_>, _: &Self::Plan) -> Option<Self::Output> {
        None
    }
    type Inputs<'a>: AsRef<[&'a Tensor]>;
    type Params<'a>;
    type Plan;
    type Output;
    #[cfg(feature = "cuda")]
    const CUDA_DTYPES: &'static [DType] = &[];
    #[cfg(feature = "cuda")]
    fn cuda(_: <Self as KernelSpec>::Args<'_>) -> Option<Result<Self::Output>> {
        None
    }

    fn infer(inputs: &Self::Inputs<'_>, params: &Self::Params<'_>) -> Result<Self::Plan>;
}

/// A backend call may borrow layouts, iterators or an output writer for one call.
pub(crate) trait KernelSpec {
    type Args<'a>;
    type Return;
    #[cfg(feature = "cuda")]
    fn run_cuda(_: Self::Args<'_>) -> Option<Self::Return> {
        None
    }
}

impl<Op: TensorOp> KernelSpec for Op {
    type Args<'a> = (Op::Inputs<'a>, Op::Params<'a>, Op::Plan);
    type Return = Result<Op::Output>;
    #[cfg(feature = "cuda")]
    fn run_cuda(args: Self::Args<'_>) -> Option<Self::Return> {
        Op::cuda(args)
    }
}

pub(crate) trait Kernel<Op: KernelSpec> {
    fn run(args: Op::Args<'_>) -> Op::Return;
}

pub(crate) trait SupportedDTypes<Op: TensorOp> {
    const DTYPES: &'static [DType];
}

#[inline]
pub(crate) fn run<Op: KernelSpec<Return = Result<T>>, T>(
    device: &Device,
    args: Op::Args<'_>,
) -> Result<T>
where
    CpuDevice: Kernel<Op>,
{
    match device {
        Device::Cpu => <CpuDevice as Kernel<Op>>::run(args),
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => Op::run_cuda(args).unwrap_or_else(|| {
            Err(Error::UnsupportedBackendOperation {
                op: std::any::type_name::<Op>(),
            })
        }),
    }
}

/// The marker selects the validation order and concrete backend implementation.
#[inline]
pub(crate) fn execute<'a, Op: TensorOp>(
    inputs: Op::Inputs<'a>,
    params: Op::Params<'a>,
) -> Result<Op::Output>
where
    CpuDevice: Kernel<Op> + SupportedDTypes<Op>,
{
    let xs = inputs.as_ref();
    let first = xs[0];
    let device = first.device().clone();
    let check_dtype = || {
        let dtypes = match device {
            Device::Cpu => <CpuDevice as SupportedDTypes<Op>>::DTYPES,
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => {
                let dtypes = Op::CUDA_DTYPES;
                if dtypes.is_empty() {
                    return Err(Error::UnsupportedBackendOperation { op: Op::ID.name() });
                }
                dtypes
            }
        };
        if dtypes.contains(&first.dtype()) {
            Ok(())
        } else {
            Err(infer::unsupported_dtype(Op::ID, first.dtype()))
        }
    };
    // Structured inference checks support first. Point and reduction
    // rules report operand or axis errors before backend support.
    let check_first = Op::MIXED_INPUTS
        || matches!(
            Op::SIGNATURE,
            crate::KernelSignature::Structured | crate::KernelSignature::Axis
        );
    if check_first {
        for x in &xs[1..] {
            if x.device() != first.device() {
                return Err(Error::DeviceMismatch);
            }
        }
        check_dtype()?;
        if !Op::MIXED_INPUTS {
            for x in &xs[1..] {
                infer::same_dtype(first.dtype(), x.dtype())?;
            }
        }
    }
    let plan = Op::infer(&inputs, &params)?;
    if let Some(output) = Op::identity(&inputs, &plan) {
        return Ok(output);
    }
    if !check_first {
        check_dtype()?;
    }
    run::<Op, _>(&device, (inputs, params, plan))
}

// Backend macros need only the operation name, independent of its frontend family.
pub(crate) use super::{
    elementwise::markers::*, linalg::markers::*, matmul::markers::*, numerics::markers::*,
    reductions::markers::*,
};

macro_rules! declare {
    (Tensor $id:ident Fixed(1) [mul, add] preserve Typed(Point)) => {
        $crate::tensor::ops::typed::declare!(@parameter $id (f64,f64) true);
    };
    (Tensor $id:ident Fixed(1) [alpha] preserve Typed(Point)) => {
        $crate::tensor::ops::typed::declare!(@parameter $id f64 true);
    };
    (Tensor $id:ident Fixed(1) [exponent] preserve Typed(Point)) => {
        $crate::tensor::ops::typed::declare!(@parameter $id f64 true);
    };
    (Tensor $id:ident Fixed(1) [negative_slope] preserve Typed(Point)) => {
        $crate::tensor::ops::typed::declare!(@parameter $id f64 false);
    };
    (Tensor $id:ident Fixed(1) [decimals] preserve Typed(Point)) => {
        $crate::tensor::ops::typed::declare!(@parameter $id i32 false);
    };
    (@parameter $id:ident $param:tt $reuse:literal) => {
        $crate::tensor::ops::typed::declare!(@op Tensor Point $id 1 [] $param, ($crate::Shape, $crate::DType)
            |xs, _| $crate::tensor::ops::infer::fixed::preserve(xs);
            const REUSE_EMPTY: bool = $reuse;
        );
    };
    (Tensor $id:ident Fixed(1) [$param:ident] $rule:ident Typed(Point)) => {
        $crate::tensor::ops::typed::declare!(@op Tensor Point $id 1 [] $crate::OpScalar, ($crate::Shape, $crate::DType)
            |xs, scalar| {
                $crate::tensor::ops::infer::same_dtype(xs[0].dtype(), scalar.dtype())?;
                $crate::tensor::ops::infer::fixed::$rule(xs)
            });
    };
    (Tensor WhereCond Fixed(3) [] special Typed(Point)) => {
        $crate::tensor::ops::typed::declare!(@mixed WhereCond 3 where_cond);
    };
    (Tensor Powi Fixed(2) [] special Typed(Point)) => {
        $crate::tensor::ops::typed::declare!(@mixed Powi 2 powi);
    };
    (@mixed $id:ident $n:literal $rule:ident) => {
        $crate::tensor::ops::typed::declare!(@op Tensor Point $id $n [special] (), ($crate::Shape, $crate::DType)
            |xs, _| $crate::tensor::ops::typed::plans::$rule(xs);
            const MIXED_INPUTS: bool = true;
        );
    };
    (Tensor MaskedSoftmax Fixed(2) [dim] special Typed(Axis)) => {
        $crate::tensor::ops::typed::declare!(@op Tensor Axis MaskedSoftmax 2 [] isize, usize
            |xs, dim| {
                $crate::tensor::ops::infer::require_mask(xs[1].dtype())?;
                let shape = xs[0].shape().broadcast_shape_binary_op(xs[1].shape())?;
                let axis = xs[0].normalize_axis(*dim)?;
                $crate::tensor::ops::infer::same_shape(shape.dims(), xs[0].dims())?;
                Ok(axis)
            };
            const MIXED_INPUTS: bool = true;
        );
    };
    (Tensor $id:ident Fixed($n:literal) [dim] $rule:ident Typed(Axis)) => {
        $crate::tensor::ops::typed::declare!(@op Tensor Axis $id $n [] isize, usize
            |xs, dim| {
                if Self::ID == $crate::OpId::Cumsum && xs[0].rank() == 0 {
                    Ok(0)
                } else {
                    xs[0].normalize_axis(*dim)
                }
            };
            fn identity(xs: &Self::Inputs<'_>, _: &Self::Plan) -> Option<Self::Output> {
                (Self::ID == $crate::OpId::Cumsum && xs[0].rank() == 0).then(|| xs[0].clone())
            }
        );
    };
    (Tensor $id:ident Fixed($n:literal) [] $rule:ident Typed(Point)) => {
        $crate::tensor::ops::typed::declare!(@op Tensor Point $id $n [$rule] (), ($crate::Shape, $crate::DType)
            |xs, _| $crate::tensor::ops::infer::fixed::$rule(xs));
    };
    (Tensor ProdAll Fixed(1) [] reduce Typed(Reduction)) => {
        $crate::tensor::ops::typed::declare!(@axes ProdAll () |xs, _| {
            $crate::tensor::ops::infer::fixed_reduction(Self::ID, xs[0].dims(), None)
        });
    };
    (Tensor $id:ident Fixed(1) [dims] reduce Typed(Reduction)) => {
        $crate::tensor::ops::typed::declare!(@axes $id &'a [isize] |xs, dims| {
            $crate::tensor::ops::infer::dims_plan(Self::ID, xs[0].dims(), dims, false)
        });
    };
    (Tensor $id:ident Fixed(1) [dims, keepdim] reduce Typed(Reduction)) => {
        $crate::tensor::ops::typed::declare!(@axes $id (&'a [isize], bool) |xs, p| {
            $crate::tensor::ops::infer::dims_plan(Self::ID, xs[0].dims(), p.0, p.1)
        });
    };
    (@axes $id:ident $params:ty |$xs:ident, $p:pat_param| $body:expr) => {
        $crate::tensor::ops::typed::declare!(@op Tensor Reduction $id 1 [] $params, $crate::tensor::ops::infer::ReductionPlan
            |$xs, $p| $body;
            fn identity(xs: &Self::Inputs<'_>, plan: &Self::Plan) -> Option<Self::Output> {
                plan.axes.is_empty().then(|| xs[0].clone())
            }
        );
    };
    (Tensor $id:ident Fixed(1) [dim,correction] reduce Typed(Reduction)) => {
        $crate::tensor::ops::typed::declare!(@op Tensor Reduction $id 1 [] (isize, usize), $crate::tensor::ops::infer::ReductionPlan
            |xs, p| $crate::tensor::ops::infer::stats_plan(Self::ID, xs[0].dims(), &[p.0], false, p.1));
    };
    ($out:ident $id:ident Fixed(1) [] reduce Typed(Reduction)) => {
        $crate::tensor::ops::typed::declare!(@reduce $out $id () |_: &()| None);
    };
    ($out:ident $id:ident Fixed(1) [dim] reduce Typed(Reduction)) => {
        $crate::tensor::ops::typed::declare!(@reduce $out $id isize |dim: &isize| Some(*dim));
    };
    (@reduce $out:ident $id:ident $params:tt $dim:expr) => {
        $crate::tensor::ops::typed::declare!(@op $out Reduction $id 1 [] $params, $crate::tensor::ops::infer::ReductionPlan
            |xs, p| $crate::tensor::ops::infer::fixed_reduction(
                $crate::OpId::$id, xs[0].dims(), ($dim)(p)
            ));
    };
    (Tensor $id:ident Fixed($n:literal) [] $rule:ident Typed(Structured)) => {
        $crate::tensor::ops::typed::declare!(@op Tensor Structured $id $n [] (), $crate::tensor::ops::typed::declare!(@plan $rule)
            |xs, _| $crate::tensor::ops::typed::plans::$rule(xs));
    };
    ($out:ident $id:ident Fixed(1) [dims,keepdim,correction] reduce Typed(Reduction)) => {
        $crate::tensor::ops::typed::declare!(@op $out Reduction $id 1 [] (&'a [isize], bool, usize),
            $crate::tensor::ops::infer::ReductionPlan
            |xs, p| $crate::tensor::ops::infer::stats_plan($crate::OpId::$id, xs[0].dims(), p.0, p.1, p.2));
    };
    (Pair $id:ident Fixed(1) [dim] order Typed(Axis)) => {
        $crate::tensor::ops::typed::declare!(@op Pair Axis $id 1 [] isize, usize
            |xs, p| xs[0].normalize_axis(*p));
    };
    (@output Tensor) => { $crate::Tensor };
    (@output Pair) => { ($crate::Tensor, $crate::Tensor) };
    (@broadcast special) => { true };
    (@broadcast broadcast) => { true };
    (@broadcast predicate) => { true };
    (@broadcast strict) => { false };
    (@broadcast preserve) => { false };
    (@plan matmul) => { $crate::Shape };
    (@plan broadcast_matmul) => { $crate::Shape };
    (@plan $rule:ident) => { () };
    (@op $out:ident $kind:ident $id:ident $n:literal [$($rule:ident)?] $params:ty, $plan:ty |$xs:ident, $p:pat_param| $body:expr $(; $extra:item)?) => {
        pub(crate) struct $id;
        impl $crate::tensor::ops::typed::TensorOp for $id {
            #[cfg(feature="cuda")]
            $crate::backend::cuda::bind!($id, cuda);
            const ID: $crate::OpId = $crate::OpId::$id;
            const SIGNATURE: $crate::KernelSignature = $crate::KernelSignature::$kind;
            $(const BROADCAST: bool = $crate::tensor::ops::typed::declare!(@broadcast $rule);)?
            $($extra)?
            type Inputs<'a> = [&'a $crate::Tensor; $n];
            type Params<'a> = $params;
            type Plan = $plan;
            type Output = $crate::tensor::ops::typed::declare!(@output $out);

            fn infer($xs: &Self::Inputs<'_>, $p: &Self::Params<'_>) -> $crate::Result<Self::Plan> {
                $body
            }
        }
    };
    ($out:ident $id:ident $arity:ident $count:tt $params:tt $rule:ident $exec:ident $(($policy:ident))?) => {};
}
pub(crate) use declare;

pub(super) mod plans {
    use super::*;
    use crate::Shape;

    pub(crate) fn where_cond([mask, a, b]: &[&Tensor; 3]) -> Result<(Shape, DType)> {
        let shape = infer::where_shape(
            mask.shape(),
            mask.dtype(),
            (a.shape(), a.dtype()),
            (b.shape(), b.dtype()),
        )?;
        Ok((checked(shape)?, a.dtype()))
    }

    pub(crate) fn powi([base, powers]: &[&Tensor; 2]) -> Result<(Shape, DType)> {
        let shape = infer::powi_shape(base.shape(), powers.shape(), powers.dtype())?;
        Ok((checked(shape)?, base.dtype()))
    }

    fn checked(shape: Shape) -> Result<Shape> {
        shape.checked_elem_count()?;
        Ok(shape)
    }
    pub(crate) fn matmul([x, y]: &[&Tensor; 2]) -> Result<Shape> {
        checked(Shape::from(infer::matrix_shape(x.dims(), y.dims())?))
    }
    pub(crate) fn broadcast_matmul([x, y]: &[&Tensor; 2]) -> Result<Shape> {
        checked(Shape::from(infer::matmul_shape(x.dims(), y.dims(), true)?))
    }
    pub(crate) fn norm(_: &[&Tensor; 1]) -> Result<()> {
        Ok(())
    }
    pub(crate) fn dot([x, y]: &[&Tensor; 2]) -> Result<()> {
        infer::check_dot(x.dims(), y.dims())
    }
    pub(crate) fn outer([x, y]: &[&Tensor; 2]) -> Result<()> {
        let dims = infer::outer_shape(x.dims(), y.dims())?;
        Shape::from(dims).checked_elem_count()?;
        Ok(())
    }
}
