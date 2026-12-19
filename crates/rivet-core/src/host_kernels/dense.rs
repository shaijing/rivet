//! Strided reference adapters for the CPU indexing and spatial kernels.
use crate::{
    BufferElement, DType, Error, HostStorageMutRef, HostStorageRef, OpId, OpParams as P, Result,
    TensorSpec,
};
use half::{bf16, f16};
use rivet_kernels::{Broadcast, Number};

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
fn invalid(id: OpId) -> Error {
    Error::InvalidArgument {
        op: id.name(),
        reason: "invalid host kernel parameters",
    }
}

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
trait Element: BufferElement + Number + PartialOrd {}
impl<T: BufferElement + Number + PartialOrd> Element for T {}

pub(super) fn run(id: OpId, p: &P, x: &[Input<'_>], y: &mut [Output<'_>]) -> Result<()> {
    let out = y.first_mut().ok_or_else(|| invalid(id))?;
    with_type!(x[0].spec.dtype, |T| {
        match id {
            OpId::IndexSelect
            | OpId::Gather
            | OpId::Scatter
            | OpId::ScatterAdd
            | OpId::IndexAdd
            | OpId::Embedding => index::apply::<T>(id, p, x, out.slice()?),
            _ => spatial::apply::<T>(id, p, x, out.dims, out.slice()?),
        }
    })
}
mod index;
mod spatial;
