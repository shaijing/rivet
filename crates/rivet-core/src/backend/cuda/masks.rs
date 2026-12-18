use super::{CudaDevice, CudaRuntime, CudaStorage};
use crate::tensor::ops::{
    internal_kernel::{self, Classification, Logic},
    typed::{Kernel, KernelSpec},
};
use crate::{DType, Error, Result, Tensor};
use cubecl::prelude::*;
use half::{bf16, f16};

#[cube(launch)]
fn classify<T: Numeric>(src: &Array<T>, dst: &mut Array<u8>, #[comptime] kind: Classification) {
    let i = ABSOLUTE_POS;
    if i < dst.len() {
        let v = f64::cast_from(src[i]);
        let yes = match comptime!(kind) {
            Classification::Nan => v.is_nan(),
            Classification::Infinite => v.is_inf(),
            Classification::Finite => !v.is_nan() && !v.is_inf(),
        };
        dst[i] = u8::cast_from(yes);
    }
}

impl Kernel<internal_kernel::Classify> for CudaDevice {
    fn run((x, kind): <internal_kernel::Classify as KernelSpec>::Args<'_>) -> Result<Tensor> {
        let a = CudaStorage::dense(x)?;
        let out = CudaStorage::empty(a.device.clone(), a.len, DType::U8)?;
        if out.len > 0 {
            with_dtype!(a.dtype, |T| classify::launch::<T, CudaRuntime>(
                &a.client(),
                out.grid(),
                CubeDim::new_1d(256),
                a.arg(),
                out.arg(),
                kind
            ));
        }
        out.tensor(x.shape().clone())
    }
}

impl Kernel<internal_kernel::ContainsNan> for CudaDevice {
    fn run((x,): <internal_kernel::ContainsNan as KernelSpec>::Args<'_>) -> Result<bool> {
        // The public result is a host bool. Only the reduced byte crosses devices.
        Ok(x.is_nan()?.any()?.cpu()?.to_vec::<u8>()?[0] != 0)
    }
}

#[cube(launch)]
fn logical(a: &Array<u8>, b: &Array<u8>, out: &mut Array<u8>, #[comptime] op: Logic) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let x = a[i] != 0u8;
        let y = b[i] != 0u8;
        out[i] = u8::cast_from(match comptime!(op) {
            Logic::And => x && y,
            Logic::Or => x || y,
            Logic::Xor => x != y,
        });
    }
}
impl Kernel<internal_kernel::Logical> for CudaDevice {
    fn run((x, y, op): <internal_kernel::Logical as KernelSpec>::Args<'_>) -> Result<Tensor> {
        for t in [x, y] {
            if t.dtype() != DType::U8 {
                return Err(Error::UnexpectedDType {
                    expected: DType::U8,
                    actual: t.dtype(),
                });
            }
        }
        let a = CudaStorage::dense(x)?;
        let b = CudaStorage::dense(y)?;
        let out = CudaStorage::empty(a.device.clone(), a.len, DType::U8)?;
        if out.len > 0 {
            logical::launch::<CudaRuntime>(
                &a.client(),
                out.grid(),
                CubeDim::new_1d(256),
                a.arg(),
                b.arg(),
                out.arg(),
                op,
            );
        }
        out.tensor(x.shape().clone())
    }
}

#[cube(launch)]
fn truth(src: &Array<u8>, out: &mut Array<u8>, #[comptime] all: bool) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let n = src.len() / out.len();
        let mut result = u8::cast_from(all);
        for j in 0..n {
            let yes = src[i * n + j] != 0u8;
            if yes != all {
                result = u8::cast_from(yes);
                break;
            }
        }
        out[i] = result;
    }
}

impl Kernel<internal_kernel::ReduceTruth> for CudaDevice {
    fn run(
        (x, dim, all, shape): <internal_kernel::ReduceTruth as KernelSpec>::Args<'_>,
    ) -> Result<Tensor> {
        if x.dtype() != DType::U8 {
            return Err(Error::UnexpectedDType {
                expected: DType::U8,
                actual: x.dtype(),
            });
        }
        let a = if let Some(axis) = dim {
            CudaStorage::dense(
                &x.permute(
                    &(0..x.rank())
                        .filter(|&i| i != axis)
                        .chain([axis])
                        .collect::<Vec<_>>(),
                )?,
            )?
        } else {
            CudaStorage::dense(x)?
        };
        let out = CudaStorage::empty(a.device.clone(), shape.checked_elem_count()?, DType::U8)?;
        if out.len > 0 {
            truth::launch::<CudaRuntime>(
                &a.client(),
                out.grid(),
                CubeDim::new_1d(256),
                a.arg(),
                out.arg(),
                all,
            );
        }
        out.tensor(shape)
    }
}
