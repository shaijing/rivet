//! Contracts for operations whose inputs do not fit a nonempty tensor array.
use super::{ExclusiveOperand, OpParams, execute::invalid_params, infer};
use crate::{
    Device, ExclusiveTensor, Generator, OpId, Result, Shape, Tensor, TensorSpec,
    backend::native::CpuDevice,
};

pub(crate) use super::{
    advanced::markers::*, construction::markers::*, contractions::markers::*, convert::markers::*,
    counts::markers::*, factories::markers::*, index::markers::*, join::markers::*,
    linalg::markers::*, linear::markers::*, masks::markers::*, ordering::markers::*,
    padding::markers::*, quantization::markers::*, sampling::markers::*, sequence::markers::*,
    spatial::markers::*, spectral::markers::*,
};

pub(crate) trait SpecialOp {
    const DEF: &'static crate::OpDef;
    const ID: OpId = Self::DEF.id;
}

// A factory may have no inputs. Its device comes from the inferred output.
// Only a random factory can borrow the stream, and that borrow cannot escape.
pub(crate) trait FactoryOp: SpecialOp {
    type Inputs<'a>: TryFrom<&'a [&'a Tensor]>;
}
pub(crate) trait FactoryKernel<Op: FactoryOp> {
    fn create(xs: Op::Inputs<'_>, params: &OpParams) -> Result<Tensor>;
}
pub(crate) trait RandomKernel<Op: FactoryOp> {
    fn draw(xs: Op::Inputs<'_>, params: &OpParams, stream: &mut Generator) -> Result<Tensor>;
}

pub(crate) fn factory<Op: FactoryOp>(
    device: &Device,
    xs: &[&Tensor],
    params: &OpParams,
) -> Result<Tensor>
where
    CpuDevice: FactoryKernel<Op>,
{
    let xs = xs.try_into().map_err(|_| invalid_params(Op::ID))?;
    match device {
        Device::Cpu => <CpuDevice as FactoryKernel<Op>>::create(xs, params),
    }
}

pub(crate) fn random<Op: FactoryOp>(
    device: &Device,
    xs: &[&Tensor],
    params: &OpParams,
    stream: &mut Generator,
) -> Result<Tensor>
where
    CpuDevice: RandomKernel<Op>,
{
    let xs = xs.try_into().map_err(|_| invalid_params(Op::ID))?;
    match device {
        Device::Cpu => <CpuDevice as RandomKernel<Op>>::draw(xs, params, stream),
    }
}

// Structured operations bind the Rust return type before dynamic erasure.
pub(crate) trait OutputOp: SpecialOp {
    type Output: super::execute::CheckedOutput + Into<crate::OpResult>;
}

pub(crate) trait OutputKernel<Op: OutputOp> {
    fn run(
        inputs: &[&Tensor],
        params: &OpParams,
        expected: &crate::OutputSpec,
    ) -> Result<Op::Output>;
}

pub(crate) fn output<Op: OutputOp>(xs: &[&Tensor], params: &OpParams) -> Result<Op::Output>
where
    CpuDevice: OutputKernel<Op>,
{
    Op::DEF.checked_output(xs, params, |expected| {
        // An empty copy_many_to has neither inputs nor output specs.
        match xs.first().map(|x| x.device()).unwrap_or(&Device::Cpu) {
            Device::Cpu => <CpuDevice as OutputKernel<Op>>::run(xs, params, expected),
        }
    })
}

pub(crate) trait JoinKernel<Op> {
    fn join(xs: &[&Tensor], shape: Shape, axis: usize) -> Result<Tensor>;
}

pub(crate) fn join<Op: SpecialOp>(xs: &[&Tensor], dim: isize) -> Result<Tensor>
where
    CpuDevice: JoinKernel<Op>,
{
    let (shape, axis) = infer::join_plan(
        Op::ID,
        dim,
        xs.iter().map(|x| (x.dims(), x.dtype(), x.device())),
    )?;
    match xs[0].device() {
        Device::Cpu => <CpuDevice as JoinKernel<Op>>::join(xs, shape, axis),
    }
}

pub(crate) trait Mutation: SpecialOp {
    type Other<'a>: MutationInputs<'a>;
}

pub(crate) trait ExclusiveKernel<Op: Mutation> {
    fn update(dst: &mut ExclusiveTensor, other: Op::Other<'_>, params: &OpParams) -> Result<()>;
}

pub(crate) trait MutationInputs<'a>: Sized {
    fn decode(other: ExclusiveOperand<'a>) -> Option<Self>;
    fn reborrow(&mut self) -> ExclusiveOperand<'_>;
}

impl<'a, const N: usize> MutationInputs<'a> for [&'a Tensor; N] {
    fn decode(other: ExclusiveOperand<'a>) -> Option<Self> {
        let ExclusiveOperand::Read(xs) = other else {
            return None;
        };
        xs.try_into().ok()
    }

    fn reborrow(&mut self) -> ExclusiveOperand<'_> {
        ExclusiveOperand::Read(self)
    }
}

impl<'a> MutationInputs<'a> for &'a mut ExclusiveTensor {
    fn decode(other: ExclusiveOperand<'a>) -> Option<Self> {
        let ExclusiveOperand::Write(x) = other else {
            return None;
        };
        Some(x)
    }

    fn reborrow(&mut self) -> ExclusiveOperand<'_> {
        ExclusiveOperand::Write(self)
    }
}

impl ExclusiveTensor {
    // Validate metadata before decoding access, just as for other dynamic calls.
    // The temporary borrow ends before either destination is written.
    fn validate_mutation(
        &self,
        id: OpId,
        other: &ExclusiveOperand<'_>,
        params: &OpParams,
    ) -> Result<()> {
        let spec = |x: &Self| TensorSpec::new(x.layout.shape(), x.dtype, x.device.clone());
        let dst = spec(self);
        let opts = params.infer_options();
        match other {
            ExclusiveOperand::Read([]) => id.infer(&[dst], &opts)?,
            ExclusiveOperand::Read([x]) => id.infer(&[dst, x.spec()], &opts)?,
            ExclusiveOperand::Read([x, y]) => id.infer(&[dst, x.spec(), y.spec()], &opts)?,
            ExclusiveOperand::Read(xs) => {
                if !id.definition().schema.inputs.accepts(xs.len() + 1) {
                    return Err(invalid_params(id));
                }
                let specs = std::iter::once(dst)
                    .chain(xs.iter().map(|x| x.spec()))
                    .collect::<Vec<_>>();
                id.infer(&specs, &opts)?
            }
            ExclusiveOperand::Write(x) => id.infer(&[dst, spec(x)], &opts)?,
        };
        Ok(())
    }

    pub(super) fn update<Op: Mutation>(
        &mut self,
        mut other: Op::Other<'_>,
        params: &OpParams,
    ) -> Result<()>
    where
        CpuDevice: ExclusiveKernel<Op>,
    {
        self.validate_mutation(Op::ID, &other.reborrow(), params)?;
        self.run_validated::<Op>(other, params)
    }

    pub(super) fn execute_mutation<Op: Mutation>(
        &mut self,
        other: ExclusiveOperand<'_>,
        params: &OpParams,
    ) -> Result<()>
    where
        CpuDevice: ExclusiveKernel<Op>,
    {
        self.validate_mutation(Op::ID, &other, params)?;
        let other = Op::Other::decode(other).ok_or_else(|| crate::Error::InvalidArgument {
            op: Op::ID.name(),
            reason: "incompatible operation parameters or operand access",
        })?;
        self.run_validated::<Op>(other, params)
    }

    fn run_validated<Op: Mutation>(&mut self, other: Op::Other<'_>, params: &OpParams) -> Result<()>
    where
        CpuDevice: ExclusiveKernel<Op>,
    {
        match self.device {
            Device::Cpu => <CpuDevice as ExclusiveKernel<Op>>::update(self, other, params),
        }
    }
}

macro_rules! declare {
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
            const DEF: &'static $crate::OpDef = &super::defs::$id;
        }
    };
    (@contract $id:ident Fixed($n:literal) exclusive) => {
        $crate::tensor::ops::special::declare!(@marker $id);
        impl $crate::tensor::ops::special::Mutation for $id {
            type Other<'a> = [&'a $crate::Tensor; $n - 1];
        }
    };
    (@contract $id:ident Fixed(2) exclusive(write)) => {
        $crate::tensor::ops::special::declare!(@marker $id);
        impl $crate::tensor::ops::special::Mutation for $id {
            type Other<'a> = &'a mut $crate::ExclusiveTensor;
        }
    };
    (@contract $id:ident Variadic(1) Join) => { $crate::tensor::ops::special::declare!(@marker $id); };
    (@contract $id:ident Fixed($n:literal) Factory) => {
        $crate::tensor::ops::special::declare!(@marker $id);
        impl $crate::tensor::ops::special::FactoryOp for $id {
            type Inputs<'a> = [&'a $crate::Tensor; $n];
        }
    };
    (@contract $id:ident Fixed($n:literal) random) => { $crate::tensor::ops::special::declare!(@contract $id Fixed($n) Factory); };
    (@contract $id:ident $arity:ident $count:tt $exec:ident $(($policy:ident))?) => {};
}
pub(crate) use declare;

// A view may change shape, offset and strides, but never owns a new allocation.
// Composite operations have no such restriction.
pub(crate) trait ViewOutput: Into<crate::OpResult> {
    fn shares_inputs(&self, inputs: &[&Tensor]) -> bool;
}

impl ViewOutput for Tensor {
    fn shares_inputs(&self, inputs: &[&Tensor]) -> bool {
        self.same_storage(inputs[0])
    }
}

impl ViewOutput for Vec<Tensor> {
    fn shares_inputs(&self, inputs: &[&Tensor]) -> bool {
        match inputs {
            [source] => self.iter().all(|view| view.same_storage(source)),
            sources => {
                self.len() == sources.len()
                    && self
                        .iter()
                        .zip(sources)
                        .all(|(view, source)| view.same_storage(source))
            }
        }
    }
}

pub(crate) fn view(
    id: OpId,
    inputs: &[&Tensor],
    output: impl ViewOutput,
) -> Result<crate::OpResult> {
    if !output.shares_inputs(inputs) {
        return Err(crate::Error::InvalidArgument {
            op: id.name(),
            reason: "view must share input storage",
        });
    }
    Ok(output.into())
}
