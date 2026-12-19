//! Contracts for operations whose inputs do not fit a nonempty tensor array.
use super::typed::KernelSpec;
use super::{OpParams, infer, output::invalid_params};
use crate::backend::dispatch::Dispatch;
use crate::{Device, ExclusiveTensor, Generator, OpId, Result, Shape, Tensor};

pub(crate) use super::{
    advanced::markers::*, construction::markers::*, contractions::markers::*, convert::markers::*,
    counts::markers::*, factories::markers::*, index::markers::*, join::markers::*,
    linalg::markers::*, linear::markers::*, masks::markers::*, ordering::markers::*,
    padding::markers::*, quantization::markers::*, sampling::markers::*, sequence::markers::*,
    spatial::markers::*, spectral::markers::*,
};

pub(crate) trait SpecialOp: Dispatch {
    const DEF: &'static crate::Primitive;
    const ID: OpId = Self::DEF.id;
}

// A factory may have no inputs. Its device comes from the inferred output.
// Only a random factory can borrow the stream, and that borrow cannot escape.
pub(crate) trait FactoryOp: SpecialOp {
    type Inputs<'a>: TryFrom<&'a [&'a Tensor]>;
}
pub(crate) fn random<Op>(
    device: &Device,
    xs: &[&Tensor],
    params: &OpParams,
    stream: &mut Generator,
) -> Result<Tensor>
where
    Op: FactoryOp
        + for<'a> KernelSpec<
            Args<'a> = (Op::Inputs<'a>, &'a OpParams, &'a mut Generator),
            Return = Result<Tensor>,
        >,
{
    #[cfg(feature = "xla")]
    if *device == Device::xla_cpu() {
        // Synchronize the new state before committing an external stream.
        // A failed draw never advances the caller's generator.
        let state = Tensor::rng_state(stream.state(), device)?;
        let (out, next) = match (Op::ID, xs, params) {
            (OpId::RandPerm, [], OpParams::RandPerm { n, .. }) => state.rng_randperm(*n)?,
            (
                OpId::Multinomial,
                [x],
                OpParams::Multinomial {
                    samples,
                    replacement,
                },
            ) => state.rng_multinomial(x, *samples, *replacement)?,
            (OpId::Rand, [], OpParams::Factory { shape, dtype, .. }) => {
                state.rng_rand(shape, *dtype)?
            }
            (OpId::Randn, [], OpParams::Factory { shape, dtype, .. }) => {
                state.rng_randn(shape, *dtype)?
            }
            (OpId::RandLike, [x], OpParams::None) => state.rng_rand(x.shape(), x.dtype())?,
            (OpId::RandnLike, [x], OpParams::None) => state.rng_randn(x.shape(), x.dtype())?,
            (
                OpId::RandInt,
                [],
                OpParams::RandInt {
                    low,
                    high,
                    shape,
                    dtype,
                    ..
                },
            ) => state.rng_randint(*low, *high, shape, *dtype)?,
            _ => return Err(invalid_params(Op::ID)),
        };
        stream.set_state(next.cpu()?.to_scalar::<i64>()? as u64);
        return Ok(out);
    }
    let xs = xs.try_into().map_err(|_| invalid_params(Op::ID))?;
    Op::run(device, (xs, params, stream))
}

// Structured operations bind the Rust return type at compile time.
pub(crate) trait OutputOp: SpecialOp {
    type Output: super::output::CheckedOutput;
}

pub(crate) fn output<Op>(xs: &[&Tensor], params: &OpParams) -> Result<Op::Output>
where
    Op: OutputOp
        + for<'a> KernelSpec<
            Args<'a> = (&'a [&'a Tensor], &'a OpParams, &'a crate::OutputSpec),
            Return = Result<Op::Output>,
        >,
{
    Op::DEF.checked_output(xs, params, |expected| {
        // An empty copy_many_to has neither inputs nor output specs.
        let device = xs.first().map(|x| x.device()).unwrap_or(&Device::Cpu);
        Op::run(device, (xs, params, expected))
    })
}

pub(crate) fn join<Op>(xs: &[&Tensor], dim: isize) -> Result<Tensor>
where
    Op: SpecialOp
        + for<'a> KernelSpec<Args<'a> = (&'a [&'a Tensor], Shape, usize), Return = Result<Tensor>>,
{
    let (shape, axis) = infer::join_plan(
        Op::ID,
        dim,
        xs.iter().map(|x| (x.dims(), x.dtype(), x.device())),
    )?;
    Op::run(xs[0].device(), (xs, shape, axis))
}

pub(crate) trait Mutation:
    SpecialOp
    + for<'a> KernelSpec<
        Args<'a> = (&'a mut ExclusiveTensor, Self::Other<'a>, &'a OpParams),
        Return = Result<()>,
    >
{
    type Other<'a>: MutationInputs;
    #[cfg(feature = "xla")]
    fn update_cpu_copy(
        dest: &mut ExclusiveTensor,
        other: Self::Other<'_>,
        params: &OpParams,
    ) -> Result<()>;
}

pub(crate) trait MutationInputs {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()>;
}

impl MutationInputs for [&Tensor; 0] {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()> {
        id.infer(std::slice::from_ref(dest.spec()), &params.infer_options())?;
        Ok(())
    }
}

impl MutationInputs for [&Tensor; 1] {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()> {
        id.infer(
            &[dest.spec().clone(), self[0].spec().clone()],
            &params.infer_options(),
        )?;
        Ok(())
    }
}

impl MutationInputs for [&Tensor; 2] {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()> {
        id.infer(
            &[
                dest.spec().clone(),
                self[0].spec().clone(),
                self[1].spec().clone(),
            ],
            &params.infer_options(),
        )?;
        Ok(())
    }
}

impl MutationInputs for &mut ExclusiveTensor {
    fn validate(&self, dest: &ExclusiveTensor, id: OpId, params: &OpParams) -> Result<()> {
        id.infer(
            &[dest.spec().clone(), self.spec().clone()],
            &params.infer_options(),
        )?;
        Ok(())
    }
}

impl ExclusiveTensor {
    pub(super) fn update<'a, Op: Mutation>(
        &'a mut self,
        other: Op::Other<'a>,
        params: &'a OpParams,
    ) -> Result<()> {
        other.validate(self, Op::ID, params)?;
        let device = self.device().clone();
        #[cfg(feature = "xla")]
        if device == Device::xla_cpu() {
            return Op::update_cpu_copy(self, other, params);
        }
        Op::run(&device, (self, other, params))
    }
}

macro_rules! declare {
    (@spec $id:ident, $args:ty, $out:ty) => {
        impl $crate::tensor::ops::typed::KernelSpec for $id {
            type Args<'a> = $args;
            type Return = $crate::Result<$out>;
        }
        $crate::backend::dispatch::bind!($id);
    };
    (@output Bool) => { bool };
    (@output Index) => { usize };
    (@output Tensor) => { $crate::Tensor };
    (@output Pair) => { ($crate::Tensor, $crate::Tensor) };
    (@output Triple) => { ($crate::Tensor, $crate::Tensor, $crate::Tensor) };
    (@output List) => { Vec<$crate::Tensor> };
    ($output:ident $id:ident $arity:ident $count:tt Structured) => {
        $crate::tensor::ops::special::declare!($output $id $arity $count Output);
    };
    ($output:ident $id:ident $arity:ident $count:tt Output) => {
        $crate::tensor::ops::special::declare!(@marker $id);
        $crate::tensor::ops::special::declare!(@spec $id, (&'a [&'a $crate::Tensor], &'a $crate::OpParams, &'a $crate::OutputSpec), <Self as $crate::tensor::ops::special::OutputOp>::Output);
        impl $crate::tensor::ops::special::OutputOp for $id {
            type Output = $crate::tensor::ops::special::declare!(@output $output);
        }
    };
    ($output:ident $id:ident $arity:ident $count:tt $exec:ident $(($policy:ident))?) => {
        $crate::tensor::ops::special::declare!(@contract $id $arity $count $exec $(($policy))?);
    };
    (@marker $id:ident) => {
        pub(crate) struct $id;
        impl $crate::tensor::ops::special::SpecialOp for $id {
            const DEF: &'static $crate::Primitive = &super::defs::$id;
        }
    };
    (@contract $id:ident Fixed($n:literal) exclusive) => {
        $crate::tensor::ops::special::declare!(@marker $id);
        $crate::tensor::ops::special::declare!(@spec $id, (&'a mut $crate::ExclusiveTensor, <Self as $crate::tensor::ops::special::Mutation>::Other<'a>, &'a $crate::OpParams), ());
        impl $crate::tensor::ops::special::Mutation for $id {
            type Other<'a> = [&'a $crate::Tensor; $n - 1];
            #[cfg(feature="xla")]
            fn update_cpu_copy(dest:&mut $crate::ExclusiveTensor,other:Self::Other<'_>,params:&$crate::OpParams)->$crate::Result<()>{
                let mut x=dest.private_copy($crate::Device::Cpu)?;
                let inputs=other.iter().map(|x|x.cpu()).collect::<$crate::Result<Vec<_>>>()?;
                let args=std::array::from_fn(|i|&inputs[i]);
                <Self as $crate::backend::dispatch::Dispatch>::run(&$crate::Device::Cpu,(&mut x,args,params))?;
                *dest=x.private_copy($crate::Device::xla_cpu())?;
                Ok(())
            }
        }
    };
    (@contract $id:ident Fixed(2) exclusive(write)) => {
        $crate::tensor::ops::special::declare!(@marker $id);
        $crate::tensor::ops::special::declare!(@spec $id, (&'a mut $crate::ExclusiveTensor, <Self as $crate::tensor::ops::special::Mutation>::Other<'a>, &'a $crate::OpParams), ());
        impl $crate::tensor::ops::special::Mutation for $id {
            type Other<'a> = &'a mut $crate::ExclusiveTensor;
            #[cfg(feature="xla")]
            fn update_cpu_copy(dest:&mut $crate::ExclusiveTensor,other:Self::Other<'_>,params:&$crate::OpParams)->$crate::Result<()>{
                let mut x=dest.private_copy($crate::Device::Cpu)?;
                let mut y=other.private_copy($crate::Device::Cpu)?;
                <Self as $crate::backend::dispatch::Dispatch>::run(&$crate::Device::Cpu,(&mut x,&mut y,params))?;
                let a=x.private_copy($crate::Device::xla_cpu())?;
                let b=y.private_copy($crate::Device::xla_cpu())?;
                *dest=a;
                *other=b;
                Ok(())
            }
        }
    };
    (@contract $id:ident Variadic(1) Join) => {
        $crate::tensor::ops::special::declare!(@marker $id);
        $crate::tensor::ops::special::declare!(@spec $id, (&'a [&'a $crate::Tensor], $crate::Shape, usize), $crate::Tensor);
    };
    (@factory $id:ident $n:literal) => {
        $crate::tensor::ops::special::declare!(@marker $id);
        impl $crate::tensor::ops::special::FactoryOp for $id {
            type Inputs<'a> = [&'a $crate::Tensor; $n];
        }
    };
    (@contract $id:ident Fixed($n:literal) Factory) => {
        $crate::tensor::ops::special::declare!(@factory $id $n);
        $crate::tensor::ops::special::declare!(@spec $id, ([&'a $crate::Tensor; $n], &'a $crate::OpParams), $crate::Tensor);
    };
    (@contract $id:ident Fixed($n:literal) random) => {
        $crate::tensor::ops::special::declare!(@factory $id $n);
        $crate::tensor::ops::special::declare!(@spec $id, ([&'a $crate::Tensor; $n], &'a $crate::OpParams, &'a mut $crate::Generator), $crate::Tensor);
    };
    (@contract $id:ident $arity:ident $count:tt $exec:ident $(($policy:ident))?) => {};
}
pub(crate) use declare;
