//! Each CUDA thread owns one strided lane along the selected axis.
use super::{CudaDevice, CudaRuntime, CudaStorage};
use crate::tensor::ops::typed::{self, Kernel, KernelSpec};
use crate::{DType, Result, Tensor};
use cubecl::prelude::*;
use half::{bf16, f16};

#[cube(launch)]
fn normalize<T: Numeric>(
    src: &Array<T>,
    mask: &Array<u8>,
    dst: &mut Array<T>,
    width: u32,
    inner: u32,
    #[comptime] masked: bool,
    #[comptime] log: bool,
) {
    let lane = ABSOLUTE_POS;
    let n = usize::cast_from(width);
    let stride = usize::cast_from(inner);
    if lane < dst.len() / n {
        let base = (lane / stride) * n * stride + lane % stride;
        let mut max = 0.0f64;
        let mut seen = false;
        for k in 0..n {
            let j = base + k * stride;
            let mut enabled = true;
            if masked {
                enabled = mask[j] != 0u8;
            }
            if enabled {
                let v = f64::cast_from(src[j]);
                if !seen || v > max || v.is_nan() {
                    max = v;
                }
                seen = true;
            }
        }
        let mut sum = 0.0f64;
        for k in 0..n {
            let j = base + k * stride;
            let mut enabled = true;
            if masked {
                enabled = mask[j] != 0u8;
            }
            if enabled {
                let v = f64::cast_from(src[j]);
                // Equal infinite maxima share probability instead of computing inf - inf.
                if v == max {
                    sum += 1.0f64;
                } else {
                    sum += (v - max).exp();
                }
            }
        }
        for k in 0..n {
            let j = base + k * stride;
            let mut enabled = true;
            if masked {
                enabled = mask[j] != 0u8;
            }
            if enabled {
                let v = f64::cast_from(src[j]);
                let mut delta = v - max;
                if v == max {
                    delta = 0.0f64;
                }
                dst[j] = if log {
                    T::cast_from(delta - sum.ln())
                } else {
                    T::cast_from(delta.exp() / sum)
                };
            } else {
                dst[j] = T::from_int(0);
            }
        }
    }
}

#[cube(launch)]
fn scan<T: Numeric, A: Numeric>(
    src: &Array<T>,
    dst: &mut Array<T>,
    width: u32,
    inner: u32,
    #[comptime] product: bool,
) {
    let lane = ABSOLUTE_POS;
    let n = usize::cast_from(width);
    let stride = usize::cast_from(inner);
    if lane < dst.len() / n {
        let base = (lane / stride) * n * stride + lane % stride;
        let mut acc = if product {
            A::from_int(1)
        } else {
            A::from_int(0)
        };
        for k in 0..n {
            let j = base + k * stride;
            let x = A::cast_from(src[j]);
            if product {
                acc *= x;
            } else {
                acc += x;
            }
            dst[j] = T::cast_from(acc);
        }
    }
}

fn along(x: &Tensor, axis: usize, mask: Option<&Tensor>, op: crate::OpId) -> Result<Tensor> {
    use crate::OpId::*;
    let a = CudaStorage::dense(x)?;
    let out = CudaStorage::empty(a.device.clone(), a.len, a.dtype)?;
    if out.len != 0 {
        let width = x.dims()[axis];
        let inner = x.dims()[axis + 1..].iter().product::<usize>() as u32;
        let grid = CubeCount::Static((a.len / width).div_ceil(256) as u32, 1, 1);
        let client = a.client();
        let dim = CubeDim::new_1d(256);
        let width = width as u32;
        if matches!(op, Cumsum | Cumprod) {
            macro_rules! launch {
                ($t:ty,$acc:ty) => {
                    scan::launch::<$t, $acc, CudaRuntime>(
                        &client,
                        grid,
                        dim,
                        a.arg(),
                        out.arg(),
                        width,
                        inner,
                        op == Cumprod,
                    )
                };
            }
            accumulate!(a.dtype, launch);
        } else {
            let m = mask
                .map(|t| CudaStorage::dense(&t.broadcast_as(x.shape().clone())?))
                .transpose()?;
            with_dtype!(a.dtype, |T| normalize::launch::<T, CudaRuntime>(
                &client,
                grid,
                dim,
                a.arg(),
                m.as_ref().unwrap_or(&a).arg(),
                out.arg(),
                width,
                inner,
                m.is_some(),
                op == LogSoftmax
            ));
        }
    }
    out.tensor(x.shape().clone())
}

macro_rules! axis_ops {
    ($($op:ident),*) => {$(
        impl Kernel<typed::$op> for CudaDevice {
            fn run(([x], _, axis): <typed::$op as KernelSpec>::Args<'_>) -> Result<Tensor> {
                along(x, axis, None, crate::OpId::$op)
            }
        }
    )*};
}
axis_ops!(Softmax, LogSoftmax, Cumsum, Cumprod);
impl Kernel<typed::MaskedSoftmax> for CudaDevice {
    fn run(([x, m], _, axis): <typed::MaskedSoftmax as KernelSpec>::Args<'_>) -> Result<Tensor> {
        along(x, axis, Some(m), crate::OpId::MaskedSoftmax)
    }
}
