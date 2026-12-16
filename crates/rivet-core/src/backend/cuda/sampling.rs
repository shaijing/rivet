//! Philox4x32-10. Each logical draw reserves one Generator step. The low
//! counter half names that step, the high half is local to rejection retries.
//! A fixed zero key lets state alone replay a stream across launch boundaries.
use super::{CudaDevice, CudaRuntime, CudaStorage, kernels::adapter};
use crate::tensor::ops::{
    special,
    typed::{Kernel, KernelSpec},
};
use crate::{DType, Device, Error, Generator, OpId, OpParams, Result, Shape, Tensor, random::STEP};
use cubecl::prelude::*;
use half::{bf16, f16};

#[cube]
fn philox(state: u64, index: usize, retry: u64) -> (u64, u64) {
    let counter = state + u64::cast_from(index) * STEP;
    let mut a = u32::cast_from(counter);
    let mut b = u32::cast_from(counter >> 32u32);
    let mut c = u32::cast_from(retry);
    let mut d = u32::cast_from(retry >> 32u32);
    let mut k = 0u32;
    let mut l = 0u32;
    #[unroll]
    for _ in 0..10 {
        let x = u64::cast_from(a) * 0xd2511f53u64;
        let y = u64::cast_from(c) * 0xcd9e8d57u64;
        a = u32::cast_from(y >> 32u32) ^ b ^ k;
        c = u32::cast_from(x >> 32u32) ^ d ^ l;
        b = u32::cast_from(y);
        d = u32::cast_from(x);
        k += 0x9e3779b9u32;
        l += 0xbb67ae85u32;
    }
    (
        (u64::cast_from(a) << 32u32) | u64::cast_from(b),
        (u64::cast_from(c) << 32u32) | u64::cast_from(d),
    )
}

#[cube]
fn below(state: u64, index: usize, width: u64) -> u64 {
    let mut retry = 0u64;
    let mut value = philox(state, index, retry).0;
    if width != 0u64 {
        let threshold = (0u64 - width) % width;
        while value < threshold {
            retry += 1u64;
            value = philox(state, index, retry).0;
        }
        value = value % width;
    }
    value
}

#[cube(launch)]
fn integers<T: Numeric>(out: &mut Array<T>, state: u64, low: u64, width: u64) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        out[i] = T::cast_from(low + below(state, i, width));
    }
}

#[cube(launch)]
fn floats<T: Numeric>(
    out: &mut Array<T>,
    state: u64,
    #[comptime] bits: u64,
    #[comptime] normal: bool,
) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let (a, b) = philox(state, i, 0u64);
        let value = if normal {
            let u = f64::cast_from(a >> 11u32) / 9007199254740992.0f64;
            let v = f64::cast_from(b >> 11u32) / 9007199254740992.0f64;
            (-2.0f64 * (1.0f64 - u).ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        } else {
            f64::cast_from(a >> (64u64 - bits)) / f64::cast_from(1u64 << bits)
        };
        out[i] = T::cast_from(value);
    }
}

// Inside-out Fisher-Yates has a loop-carried dependency. One lane updates
// the resident permutation without a host copy or a second allocation.
#[cube(launch)]
fn permutation(out: &mut Array<i64>, state: u64) {
    out[0] = 0i64;
    for i in 1..out.len() {
        let j = usize::cast_from(below(state, i - 1, u64::cast_from(i + 1)));
        if j != i {
            out[i] = out[j];
        }
        out[j] = i64::cast_from(i);
    }
}

fn allocate(device: &Device, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
    let Device::Cuda(index) = device else {
        return Err(Error::Cuda("expected CUDA device".into()));
    };
    CudaStorage::empty(super::device(*index)?, shape.checked_elem_count()?, dtype)
}

fn finish(out: CudaStorage, shape: &Shape, rng: &mut Generator, draws: usize) -> Result<Tensor> {
    let tensor = out.tensor(shape.clone())?;
    rng.set_state(rng.state().wrapping_add(STEP.wrapping_mul(draws as u64)));
    Ok(tensor)
}

fn float(
    shape: &Shape,
    dtype: DType,
    device: &Device,
    rng: &mut Generator,
    normal: bool,
) -> Result<Tensor> {
    let bits = u64::from(Tensor::uniform_bits(
        dtype,
        if normal { "randn" } else { "rand" },
    )?);
    let out = allocate(device, shape, dtype)?;
    let n = out.len;
    if n > 0 {
        with_dtype!(dtype, |T| floats::launch::<T, CudaRuntime>(
            &out.client(),
            out.grid(),
            CubeDim::new_1d(256),
            out.arg(),
            rng.state(),
            bits,
            normal
        ));
    }
    finish(out, shape, rng, n)
}

fn integer(
    low: i128,
    high: i128,
    shape: &Shape,
    dtype: DType,
    device: &Device,
    rng: &mut Generator,
) -> Result<Tensor> {
    let width = Tensor::randint_width(low, high, dtype)?;
    with_dtype!(dtype, |T| {
        let out = allocate(device, shape, dtype)?;
        let n = out.len;
        if n > 0 {
            integers::launch::<T, CudaRuntime>(
                &out.client(),
                out.grid(),
                CubeDim::new_1d(256),
                out.arg(),
                rng.state(),
                low as u64,
                width,
            );
        }
        finish(out, shape, rng, n)
    })
}

fn perm(n: usize, device: &Device, rng: &mut Generator) -> Result<Tensor> {
    let shape = n.into();
    let out = allocate(device, &shape, DType::I64)?;
    if n > 0 {
        permutation::launch::<CudaRuntime>(
            &out.client(),
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            out.arg(),
            rng.state(),
        );
    }
    finish(out, &shape, rng, n.saturating_sub(1))
}

adapter!(
    Rand,
    (
        [],
        OpParams::Factory {
            shape,
            dtype,
            device
        },
        rng
    ),
    float(shape, *dtype, device, rng, false)
);
adapter!(
    Randn,
    (
        [],
        OpParams::Factory {
            shape,
            dtype,
            device
        },
        rng
    ),
    float(shape, *dtype, device, rng, true)
);
adapter!(
    RandLike,
    ([x], OpParams::None, rng),
    float(x.shape(), x.dtype(), x.device(), rng, false)
);
adapter!(
    RandnLike,
    ([x], OpParams::None, rng),
    float(x.shape(), x.dtype(), x.device(), rng, true)
);
adapter!(
    RandInt,
    (
        [],
        OpParams::RandInt {
            low,
            high,
            shape,
            dtype,
            device
        },
        rng
    ),
    integer(*low, *high, shape, *dtype, device, rng)
);
adapter!(
    RandPerm,
    ([], OpParams::RandPerm { n, device }, rng),
    perm(*n, device, rng)
);
adapter!(
    Multinomial,
    (
        [x],
        OpParams::Multinomial {
            samples,
            replacement
        },
        rng
    ),
    weighted(x, *samples, *replacement, rng)
);

// One lane per row. Reuse the scratch row as a CDF or exponential race
// scores. Only validation status crosses back to the host.
#[cube(launch)]
fn rows<T: Numeric>(
    src: &Array<T>,
    scratch: &mut Array<f64>,
    out: &mut Array<i64>,
    status: &mut Array<u8>,
    state: u64,
    #[comptime] replacement: bool,
) {
    let row = ABSOLUTE_POS;
    if row < status.len() {
        let n = src.len() / status.len();
        let count = out.len() / status.len();
        let base = row * n;
        let mut positive = 0usize;
        let mut max = 0.0f64;
        let mut error = 0u8;
        for j in 0..n {
            let w = f64::cast_from(src[base + j]);
            if w.is_nan() || w.is_inf() || w < 0.0f64 {
                error = 1u8;
            }
            if w > 0.0f64 {
                positive += 1usize;
                if w > max {
                    max = w;
                }
            }
        }
        if error == 0u8 && (positive == 0usize || (!replacement && positive < count)) {
            error = 2u8;
        }
        status[row] = error;
        if error == 0u8 {
            let mut sum = 0.0f64;
            let mut last = 0usize;
            for j in 0..n {
                let w = f64::cast_from(src[base + j]);
                if replacement {
                    sum += w / max;
                    scratch[base + j] = sum;
                    if w > 0.0f64 {
                        last = j;
                    }
                } else {
                    let mut score = 1.0e30f64;
                    if w > 0.0f64 {
                        let a = philox(state, base + j, 0u64).0;
                        let u = (f64::cast_from(a >> 12u32) + 0.5f64) / 4503599627370496.0f64;
                        score = (-u.ln()).ln() - w.ln();
                    }
                    scratch[base + j] = score;
                }
            }
            for k in 0..count {
                let i = row * count + k;
                let mut index = 0usize;
                if replacement {
                    let a = philox(state, i, 0u64).0;
                    let draw = f64::cast_from(a >> 11u32) / 9007199254740992.0f64 * sum;
                    let mut hi = last;
                    while index < hi {
                        let mid = index + (hi - index) / 2usize;
                        if scratch[base + mid] <= draw {
                            index = mid + 1usize;
                        } else {
                            hi = mid;
                        }
                    }
                } else {
                    for j in 1..n {
                        if scratch[base + j] < scratch[base + index] {
                            index = j;
                        }
                    }
                    scratch[base + index] = 1.0e30f64;
                }
                out[i] = i64::cast_from(index);
            }
        }
    }
}

fn weighted(x: &Tensor, samples: usize, replacement: bool, rng: &mut Generator) -> Result<Tensor> {
    let shape = x.multinomial_shape(samples, replacement)?;
    let out = allocate(x.device(), &shape, DType::I64)?;
    if out.len == 0 {
        return finish(out, &shape, rng, 0);
    }
    let src = CudaStorage::dense(x)?;
    let scratch = CudaStorage::empty(src.device.clone(), src.len, DType::F64)?;
    let status = CudaStorage::empty(src.device.clone(), out.len / samples, DType::U8)?;
    let client = src.client();
    with_dtype!(src.dtype, |T| rows::launch::<T, CudaRuntime>(
        &client,
        status.grid(),
        CubeDim::new_1d(256),
        src.arg(),
        scratch.arg(),
        out.arg(),
        status.arg(),
        rng.state(),
        replacement
    ));
    let errors = client
        .read_one(status.handle)
        .map_err(|e| Error::Cuda(e.to_string()))?;
    for &code in u8::from_bytes(&errors) {
        if code != 0 {
            return Err(Error::InvalidArgument {
                op: "multinomial",
                reason: if code == 1 {
                    "weights must be finite and nonnegative"
                } else {
                    "not enough positive weights"
                },
            });
        }
    }
    let draws = if replacement { out.len } else { src.len };
    finish(out, &shape, rng, draws)
}
