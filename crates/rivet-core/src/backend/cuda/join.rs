//! Write each packed input into its own disjoint slices of the final output.
use super::{CudaDevice, CudaRuntime, CudaStorage};
use crate::tensor::ops::{
    special,
    typed::{Kernel, KernelSpec},
};
use crate::{DType, Result, Shape, Tensor};
use cubecl::prelude::*;
use half::{bf16, f16};

#[cube(launch)]
fn paste<T: Numeric>(src: &Array<T>, dst: &mut Array<T>, block: u32, stride: u32, offset: u32) {
    let i = ABSOLUTE_POS;
    if i < src.len() {
        let n = usize::cast_from(block);
        dst[(i / n) * usize::cast_from(stride) + usize::cast_from(offset) + i % n] = src[i];
    }
}
fn join(xs: &[&Tensor], shape: Shape, axis: usize, stack: bool) -> Result<Tensor> {
    let mut inputs = xs.iter().map(|x| CudaStorage::dense(x));
    let first = inputs.next().ok_or(crate::Error::EmptyTensorList)??;
    let out = CudaStorage::empty(
        first.device.clone(),
        shape.checked_elem_count()?,
        first.dtype,
    )?;
    if out.len > 0 {
        let inner = shape.dims()[axis + 1..].iter().product::<usize>();
        let stride = shape.dims()[axis] * inner;
        let mut offset = 0;
        for (x, a) in xs.iter().zip(std::iter::once(Ok(first)).chain(inputs)) {
            let a = a?;
            let block = if stack { inner } else { x.dims()[axis] * inner };
            if block == 0 {
                continue;
            }
            with_dtype!(a.dtype, |T| paste::launch::<T, CudaRuntime>(
                &a.client(),
                a.grid(),
                CubeDim::new_1d(256),
                a.arg(),
                out.arg(),
                block as u32,
                stride as u32,
                offset as u32
            ));
            offset += block;
        }
    }
    out.tensor(shape)
}
impl Kernel<special::Cat> for CudaDevice {
    fn run((xs, shape, axis): <special::Cat as KernelSpec>::Args<'_>) -> Result<Tensor> {
        join(xs, shape, axis, false)
    }
}
impl Kernel<special::Stack> for CudaDevice {
    fn run((xs, shape, axis): <special::Stack as KernelSpec>::Args<'_>) -> Result<Tensor> {
        join(xs, shape, axis, true)
    }
}
