//! Group reduced dimensions into dense lanes without transferring values to the host.
use super::{CudaDevice, CudaRuntime, CudaStorage};
use crate::tensor::ops::{
    infer::ReductionPlan,
    typed::{self, Kernel, KernelSpec},
};
use crate::{DType, OpId, Result, Tensor};
use cubecl::prelude::*;
use half::{bf16, f16};

fn lanes(x: &Tensor, p: &ReductionPlan) -> Result<CudaStorage> {
    let order: Vec<_> = (0..x.rank())
        .filter(|i| !p.axes.contains(i))
        .chain(p.axes.iter().copied())
        .collect();
    CudaStorage::dense(&x.permute(&order)?)
}

#[cube(launch)]
fn aggregate<T: Numeric, A: Numeric>(
    src: &Array<T>,
    dst: &mut Array<T>,
    #[comptime] product: bool,
) {
    let i = ABSOLUTE_POS;
    if i < dst.len() {
        let width = src.len() / dst.len();
        let mut acc = if product {
            A::from_int(1)
        } else {
            A::from_int(0)
        };
        for k in 0..width {
            let x = A::cast_from(src[i * width + k]);
            if product {
                acc *= x;
            } else {
                acc += x;
            }
        }
        dst[i] = T::cast_from(acc);
    }
}

#[cube(launch)]
fn extremum<T: Numeric, O: Numeric>(
    src: &Array<T>,
    dst: &mut Array<O>,
    #[comptime] minimum: bool,
    #[comptime] index: bool,
) {
    let i = ABSOLUTE_POS;
    if i < dst.len() {
        let width = src.len() / dst.len();
        let mut best = src[i * width];
        let mut pos = 0usize;
        for k in 1..width {
            let v = src[i * width + k];
            let wins = if minimum { v < best } else { v > best };
            if wins || (f64::cast_from(v).is_nan() && !f64::cast_from(best).is_nan()) {
                best = v;
                pos = k;
            }
        }
        dst[i] = if index {
            O::cast_from(pos)
        } else {
            O::cast_from(best)
        };
    }
}

#[cube(launch)]
fn moments<T: Numeric>(
    src: &Array<T>,
    dst: &mut Array<T>,
    means: &mut Array<T>,
    correction: u32,
    #[comptime] op: OpId,
    #[comptime] joint: bool,
) {
    let i = ABSOLUTE_POS;
    if i < dst.len() {
        let width = src.len() / dst.len();
        let mut mean = 0.0f64;
        let mut m2 = 0.0f64;
        for k in 0..width {
            let v = f64::cast_from(src[i * width + k]);
            if comptime!(op == OpId::Mean) {
                mean += v;
            } else {
                let delta = v - mean;
                mean += delta / f64::cast_from(k + 1);
                m2 += delta * (v - mean);
            }
        }
        if joint {
            means[i] = T::cast_from(mean);
        }
        if comptime!(op == OpId::Mean) {
            dst[i] = T::cast_from(mean / f64::cast_from(width));
        } else {
            let variance = m2 / (f64::cast_from(width) - f64::cast_from(correction));
            dst[i] = if comptime!(op == OpId::Std) {
                T::cast_from(variance.sqrt())
            } else {
                T::cast_from(variance)
            };
        }
    }
}

#[cube(launch)]
fn log_sum_exp<T: Numeric>(src: &Array<T>, out: &mut Array<T>) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let n = src.len() / out.len();
        let mut peak = f64::cast_from(src[i * n]);
        for j in 1..n {
            let x = f64::cast_from(src[i * n + j]);
            if x > peak || x.is_nan() {
                peak = x;
            }
        }
        if peak.is_inf() || peak.is_nan() {
            out[i] = T::cast_from(peak);
        } else {
            let mut total = 0.0f64;
            for j in 0..n {
                total += (f64::cast_from(src[i * n + j]) - peak).exp();
            }
            out[i] = T::cast_from(peak + total.ln());
        }
    }
}

fn reduce(x: &Tensor, p: ReductionPlan, op: OpId, joint: bool) -> Result<(Tensor, Option<Tensor>)> {
    let a = lanes(x, &p)?;
    let index = matches!(op, OpId::ArgMin | OpId::ArgMax);
    let minimum = matches!(op, OpId::Min | OpId::ArgMin);
    let out = CudaStorage::empty(
        a.device.clone(),
        p.shape.checked_elem_count()?,
        if index { DType::I64 } else { a.dtype },
    )?;
    let means = joint
        .then(|| CudaStorage::empty(a.device.clone(), out.len, a.dtype))
        .transpose()?;
    if out.len > 0 {
        let client = a.client();
        let dim = CubeDim::new_1d(256);
        match op {
            OpId::Sum | OpId::Prod => {
                // Use unsigned accumulators for wrapping arithmetic on signed integers.
                macro_rules! launch {
                    ($t:ty,$acc:ty) => {
                        aggregate::launch::<$t, $acc, CudaRuntime>(
                            &client,
                            out.grid(),
                            dim,
                            a.arg(),
                            out.arg(),
                            op == OpId::Prod,
                        )
                    };
                }
                accumulate!(a.dtype, launch);
            }
            OpId::LogSumExp => with_dtype!(a.dtype, |T| log_sum_exp::launch::<T, CudaRuntime>(
                &client,
                out.grid(),
                dim,
                a.arg(),
                out.arg()
            )),
            OpId::Mean | OpId::Var | OpId::Std => {
                let extra = means.as_ref().unwrap_or(&out);
                with_dtype!(a.dtype, |T| moments::launch::<T, CudaRuntime>(
                    &client,
                    out.grid(),
                    dim,
                    a.arg(),
                    out.arg(),
                    extra.arg(),
                    p.correction as u32,
                    op,
                    joint
                ));
            }
            _ => with_dtype!(a.dtype, |T| if index {
                extremum::launch::<T, i64, CudaRuntime>(
                    &client,
                    out.grid(),
                    dim,
                    a.arg(),
                    out.arg(),
                    minimum,
                    true,
                )
            } else {
                extremum::launch::<T, T, CudaRuntime>(
                    &client,
                    out.grid(),
                    dim,
                    a.arg(),
                    out.arg(),
                    minimum,
                    false,
                )
            }),
        }
    }
    Ok((
        out.tensor(p.shape.clone())?,
        means.map(|m| m.tensor(p.shape)).transpose()?,
    ))
}

macro_rules! reductions {
    ($kind:ident: $($op:ident),+) => {$(
        impl Kernel<typed::$op> for CudaDevice {
            fn run(([x], _, plan): <typed::$op as KernelSpec>::Args<'_>) -> Result<Tensor> {
                Ok(reduce(x, plan, OpId::$kind, false)?.0)
            }
        }
    )+};
}
macro_rules! joint {
    ($kind:ident: $($op:ident),+) => {$(
        impl Kernel<typed::$op> for CudaDevice {
            fn run(([x], _, plan): <typed::$op as KernelSpec>::Args<'_>) -> Result<(Tensor, Tensor)> {
                let (value, mean) = reduce(x, plan, OpId::$kind, true)?;
                Ok((value, mean.expect("joint reduction requested both outputs")))
            }
        }
    )+};
}
reductions!(LogSumExp:  LogSumExp,  LogSumExpDims,  LogSumExpKeepdim);
reductions!(Sum: Sum, SumKeepdim, SumDims, SumAll);
reductions!(Prod: Prod, ProdKeepdim, ProdDims, ProdAll);
reductions!(Mean: Mean, MeanKeepdim, MeanDims, MeanAll);
reductions!(Min: Min, MinKeepdim, MinDims, MinAll);
reductions!(Max: Max, MaxKeepdim, MaxDims, MaxAll);
reductions!(ArgMin: ArgMin, ArgMinKeepdim);
reductions!(ArgMax: ArgMax, ArgMaxKeepdim);
reductions!(Var: Var, VarKeepdim, VarDims, VarWithCorrection);
joint!(Var: VarMean, VarMeanDims);
reductions!(Std: Std, StdKeepdim, StdDims, StdWithCorrection);
joint!(Std: StdMean, StdMeanDims);

// Scaled sum of squares avoids intermediate overflow and underflow.
#[cube(launch)]
fn l2<T: Numeric>(src: &Array<T>, out: &mut Array<T>) {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    for i in 0..src.len() {
        let x = f64::cast_from(src[i]).abs();
        if x.is_nan() || x.is_inf() {
            scale = x;
            break;
        }
        if x > scale {
            let r = scale / x;
            ssq = 1.0f64 + ssq * r * r;
            scale = x;
        } else if x > 0.0f64 {
            let r = x / scale;
            ssq += r * r;
        }
    }
    out[0] = T::cast_from(scale * ssq.sqrt());
}

impl Kernel<typed::Norm> for CudaDevice {
    fn run(([x], (), ()): <typed::Norm as KernelSpec>::Args<'_>) -> Result<Tensor> {
        let a = CudaStorage::dense(x)?;
        let out = CudaStorage::empty(a.device.clone(), 1, a.dtype)?;
        with_dtype!(a.dtype, |T| l2::launch::<T, CudaRuntime>(
            &a.client(),
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            a.arg(),
            out.arg()
        ));
        out.tensor(().into())
    }
}
