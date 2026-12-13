//! Stream-local cuDNN convolution plans. Unsupported signatures use the
//! tensor-composition implementation instead.
use std::{
    collections::HashMap,
    ffi::{CStr, c_void},
    ptr::{from_ref, null_mut},
    sync::{Arc, OnceLock},
    time::Instant,
};

use cudarc::cudnn::sys::{self as api, *};

use super::{Buffer, CudaDevice, CudaStorage, checked_len};
use crate::{ConvOptions, DType, Error, Layout, Result, Shape, backend::BackendStorage};

const MIB: usize = 1024 * 1024;
const CACHE_LIMIT: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Policy {
    workspace_limit: usize,
    deterministic: bool,
    allow_tf32: bool,
    benchmark: bool,
}

fn enabled(name: &str) -> bool {
    std::env::var_os(name).as_deref() == Some(std::ffi::OsStr::new("1"))
}

fn policy() -> Policy {
    static POLICY: OnceLock<Policy> = OnceLock::new();
    *POLICY.get_or_init(|| Policy {
        workspace_limit: std::env::var("RIVET_CUDNN_WORKSPACE_MIB")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .and_then(|mib| mib.checked_mul(MIB))
            .unwrap_or(64 * MIB),
        deterministic: enabled("RIVET_CUDNN_DETERMINISTIC"),
        allow_tf32: enabled("RIVET_CUDNN_ALLOW_TF32"),
        benchmark: enabled("RIVET_CUDNN_BENCHMARK"),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Direction {
    Forward,
    Input,
    Weight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Signature {
    direction: Direction,
    x: [i32; 4],
    w: [i32; 4],
    y: [i32; 4],
    padding: [i32; 2],
    stride: [i32; 2],
    dilation: [i32; 2],
    groups: i32,
    dtype: DType,
    channels_last: bool,
    policy: Policy,
}

fn ints<const N: usize>(values: [usize; N]) -> Option<[i32; N]> {
    let mut out = [0; N];
    for (output, value) in out.iter_mut().zip(values) {
        *output = i32::try_from(value).ok()?;
    }
    Some(out)
}

impl Signature {
    fn new(
        direction: Direction,
        [x, w, y]: [[usize; 4]; 3],
        options: ConvOptions<2>,
        dtype: DType,
        channels_last: bool,
    ) -> Option<Self> {
        // ND tensor descriptor extents and strides use signed 32-bit integers.
        for dims in [x, w, y] {
            if dims.contains(&0)
                || dims
                    .iter()
                    .try_fold(1usize, |size, &n| size.checked_mul(n))?
                    > i32::MAX as usize
            {
                return None;
            }
        }
        Some(Self {
            direction,
            x: ints(x)?,
            w: ints(w)?,
            y: ints(y)?,
            padding: ints(options.padding)?,
            stride: ints(options.stride)?,
            dilation: ints(options.dilation)?,
            groups: i32::try_from(options.groups).ok()?,
            dtype,
            channels_last,
            policy: policy(),
        })
    }
}

fn status(status: cudnnStatus_t) -> Result<()> {
    if status == cudnnStatus_t::CUDNN_STATUS_SUCCESS {
        Ok(())
    } else {
        // SAFETY: cuDNN returns a static, null-terminated string for its status.
        let message = unsafe { CStr::from_ptr(api::cudnnGetErrorString(status)) };
        Err(Error::Cuda(format!(
            "cuDNN {status:?}: {}",
            message.to_string_lossy()
        )))
    }
}

fn unsupported(value: cudnnStatus_t) -> bool {
    // cuDNN 9 places unsupported operations and unsupported runtime
    // prerequisites in this status family.
    (3000..4000).contains(&(value as u32))
        || value == cudnnStatus_t::CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED
}

pub(crate) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        if std::env::var_os("RIVET_CUDNN").as_deref() == Some(std::ffi::OsStr::new("0")) {
            return false;
        }
        // SAFETY: each loader is used only after its library is found.
        unsafe {
            if !api::is_culib_present() {
                return false;
            }
            // Resolve Rivet's cuBLAS first so both backends use its matching
            // cuBLASLt. cuDNN wheels can carry a different library search path.
            if cudarc::cublas::sys::is_culib_present() {
                let _ = cudarc::cublas::sys::culib();
            }
            api::cudnnGetVersion() / 10000 == 9
        }
    })
}

macro_rules! descriptor {
    ($name:ident, $raw:ty, $create:ident, $destroy:ident) => {
        #[derive(Debug)]
        struct $name($raw);
        impl $name {
            fn new() -> Result<Self> {
                let mut raw = null_mut();
                // SAFETY: cuDNN initializes the output handle on success.
                status(unsafe { api::$create(&mut raw) })?;
                Ok(Self(raw))
            }
        }
        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: this object owns the descriptor exclusively.
                unsafe { api::$destroy(self.0) };
            }
        }
    };
}

descriptor!(
    TensorDesc,
    cudnnTensorDescriptor_t,
    cudnnCreateTensorDescriptor,
    cudnnDestroyTensorDescriptor
);
descriptor!(
    FilterDesc,
    cudnnFilterDescriptor_t,
    cudnnCreateFilterDescriptor,
    cudnnDestroyFilterDescriptor
);
descriptor!(
    ConvDesc,
    cudnnConvolutionDescriptor_t,
    cudnnCreateConvolutionDescriptor,
    cudnnDestroyConvolutionDescriptor
);
#[derive(Debug)]
struct RawHandle(cudnnHandle_t, Arc<cuda_core::Stream>);

impl RawHandle {
    fn new(device: &CudaDevice) -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: the current CUDA context has been bound by the caller.
        status(unsafe { api::cudnnCreate(&mut raw) })?;
        let handle = Self(raw, device.stream().clone());
        // SAFETY: the stream is retained in the handle and belongs to its context.
        status(unsafe { api::cudnnSetStream(raw, handle.1.cu_stream().cast()) })?;
        Ok(handle)
    }
}

impl Drop for RawHandle {
    fn drop(&mut self) {
        if self.1.context().bind_to_thread().is_ok() {
            // SAFETY: the handle owns its cuDNN context and retains the stream.
            unsafe { api::cudnnDestroy(self.0) };
        }
    }
}

#[derive(Debug)]
struct Descriptors {
    x: TensorDesc,
    w: FilterDesc,
    y: TensorDesc,
    conv: ConvDesc,
}

impl Descriptors {
    fn new(sig: Signature) -> Result<Option<Self>> {
        let dtype = match sig.dtype {
            DType::F32 => cudnnDataType_t::CUDNN_DATA_FLOAT,
            DType::F64 => cudnnDataType_t::CUDNN_DATA_DOUBLE,
            DType::F16 => cudnnDataType_t::CUDNN_DATA_HALF,
            DType::BF16 => cudnnDataType_t::CUDNN_DATA_BFLOAT16,
            _ => return Ok(None),
        };
        let compute = if sig.dtype == DType::F64 {
            cudnnDataType_t::CUDNN_DATA_DOUBLE
        } else {
            cudnnDataType_t::CUDNN_DATA_FLOAT
        };
        let format = if sig.channels_last {
            cudnnTensorFormat_t::CUDNN_TENSOR_NHWC
        } else {
            cudnnTensorFormat_t::CUDNN_TENSOR_NCHW
        };
        let descriptors = Self {
            x: TensorDesc::new()?,
            w: FilterDesc::new()?,
            y: TensorDesc::new()?,
            conv: ConvDesc::new()?,
        };
        let d = &descriptors;
        // SAFETY: all descriptors are owned and the fixed-size arrays match
        // the counts passed to cuDNN.
        let results = unsafe {
            [
                api::cudnnSetTensorNdDescriptorEx(d.x.0, format, dtype, 4, sig.x.as_ptr()),
                api::cudnnSetFilterNdDescriptor(d.w.0, dtype, format, 4, sig.w.as_ptr()),
                api::cudnnSetTensorNdDescriptorEx(d.y.0, format, dtype, 4, sig.y.as_ptr()),
                api::cudnnSetConvolutionNdDescriptor(
                    d.conv.0,
                    2,
                    sig.padding.as_ptr(),
                    sig.stride.as_ptr(),
                    sig.dilation.as_ptr(),
                    cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION,
                    compute,
                ),
            ]
        };
        for result in results {
            if unsupported(result) {
                return Ok(None);
            }
            status(result)?;
        }
        let math = match sig.dtype {
            DType::F32 if !sig.policy.allow_tf32 => cudnnMathType_t::CUDNN_FMA_MATH,
            DType::F32 | DType::F64 => cudnnMathType_t::CUDNN_DEFAULT_MATH,
            _ => cudnnMathType_t::CUDNN_TENSOR_OP_MATH,
        };
        // SAFETY: the convolution descriptor has been initialized.
        unsafe {
            status(api::cudnnSetConvolutionGroupCount(d.conv.0, sig.groups))?;
            status(api::cudnnSetConvolutionMathType(d.conv.0, math))?;
        }
        Ok(Some(descriptors))
    }
}

#[derive(Clone, Copy, Debug)]
enum Algorithm {
    Forward(cudnnConvolutionFwdAlgo_t),
    Input(cudnnConvolutionBwdDataAlgo_t),
    Weight(cudnnConvolutionBwdFilterAlgo_t),
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    algorithm: Algorithm,
    workspace: usize,
    math: cudnnMathType_t,
}

#[derive(Debug)]
struct Plan {
    descriptors: Descriptors,
    candidates: Vec<Candidate>,
    selected: Option<Candidate>,
}

impl Plan {
    fn choose(handle: &RawHandle, signature: Signature) -> Result<Option<Self>> {
        let Some(descriptors) = Descriptors::new(signature)? else {
            return Ok(None);
        };
        let d = &descriptors;
        // The heuristic API normally returns a short list sorted by estimated
        // time. Ask cuDNN for its bound so no supported candidate is skipped.
        macro_rules! choose {
            ($max:ident, $query:ident, $perf:ty, $variant:ident, $a:expr, $b:expr, $out:expr) => {{
                let mut max = 0;
                // SAFETY: cuDNN writes the count via a valid host pointer.
                let result = unsafe { api::$max(handle.0, &mut max) };
                if unsupported(result) {
                    return Ok(None);
                }
                status(result)?;
                if max <= 0 {
                    return Ok(None);
                }
                let mut entries = vec![std::mem::MaybeUninit::<$perf>::uninit(); max as usize];
                let mut returned = 0;
                // SAFETY: descriptors are initialized and the result array has
                // room for the requested number of records.
                let result = unsafe {
                    api::$query(
                        handle.0,
                        $a,
                        $b,
                        d.conv.0,
                        $out,
                        max,
                        &mut returned,
                        entries.as_mut_ptr().cast(),
                    )
                };
                if unsupported(result) {
                    return Ok(None);
                }
                status(result)?;
                entries
                    .into_iter()
                    .take(returned as usize)
                    .filter_map(|entry| {
                        // SAFETY: only records reported as written are visited.
                        let entry = unsafe { entry.assume_init() };
                        let math_supported = signature.dtype != DType::F32
                            || entry.mathType == cudnnMathType_t::CUDNN_FMA_MATH
                            || (signature.policy.allow_tf32
                                && entry.mathType == cudnnMathType_t::CUDNN_DEFAULT_MATH);
                        (entry.status == cudnnStatus_t::CUDNN_STATUS_SUCCESS
                            && entry.memory <= signature.policy.workspace_limit
                            && (!signature.policy.deterministic
                                || entry.determinism == cudnnDeterminism_t::CUDNN_DETERMINISTIC)
                            && math_supported)
                            .then_some(Candidate {
                                algorithm: Algorithm::$variant(entry.algo),
                                workspace: entry.memory,
                                math: entry.mathType,
                            })
                    })
                    .collect::<Vec<_>>()
            }};
        }
        let candidates = match signature.direction {
            Direction::Forward => choose!(
                cudnnGetConvolutionForwardAlgorithmMaxCount,
                cudnnGetConvolutionForwardAlgorithm_v7,
                cudnnConvolutionFwdAlgoPerf_t,
                Forward,
                d.x.0,
                d.w.0,
                d.y.0
            ),
            Direction::Input => choose!(
                cudnnGetConvolutionBackwardDataAlgorithmMaxCount,
                cudnnGetConvolutionBackwardDataAlgorithm_v7,
                cudnnConvolutionBwdDataAlgoPerf_t,
                Input,
                d.w.0,
                d.y.0,
                d.x.0
            ),
            Direction::Weight => choose!(
                cudnnGetConvolutionBackwardFilterAlgorithmMaxCount,
                cudnnGetConvolutionBackwardFilterAlgorithm_v7,
                cudnnConvolutionBwdFilterAlgoPerf_t,
                Weight,
                d.x.0,
                d.y.0,
                d.w.0
            ),
        };
        Ok((!candidates.is_empty()).then_some(Self {
            descriptors,
            candidates,
            selected: None,
        }))
    }

    fn set_math(&self, candidate: Candidate) -> Result<()> {
        // SAFETY: the math mode belongs to the selected algorithm.
        status(unsafe { api::cudnnSetConvolutionMathType(self.descriptors.conv.0, candidate.math) })
    }

    fn run(
        &self,
        handle: &RawHandle,
        candidate: Candidate,
        dtype: DType,
        lhs: &Buffer,
        rhs: &Buffer,
        output: &Buffer,
        workspace: Option<&Buffer>,
    ) -> Result<bool> {
        let (alpha32, beta32) = (1.0f32, 0.0f32);
        let (alpha64, beta64) = (1.0f64, 0.0f64);
        let (alpha, beta): (*const c_void, *const c_void) = if dtype == DType::F64 {
            (from_ref(&alpha64).cast(), from_ref(&beta64).cast())
        } else {
            (from_ref(&alpha32).cast(), from_ref(&beta32).cast())
        };
        let (a, b, out) = (
            lhs.ptr() as *const c_void,
            rhs.ptr() as *const c_void,
            output.ptr() as *mut c_void,
        );
        let scratch = workspace.map_or(null_mut(), |buffer| buffer.ptr() as *mut c_void);
        let d = &self.descriptors;
        // SAFETY: the buffers match the cached signature and are retained on
        // the owning stream. The workspace meets the selected algorithm's size.
        let result = unsafe {
            match candidate.algorithm {
                Algorithm::Forward(algo) => api::cudnnConvolutionForward(
                    handle.0,
                    alpha,
                    d.x.0,
                    a,
                    d.w.0,
                    b,
                    d.conv.0,
                    algo,
                    scratch,
                    candidate.workspace,
                    beta,
                    d.y.0,
                    out,
                ),
                Algorithm::Input(algo) => api::cudnnConvolutionBackwardData(
                    handle.0,
                    alpha,
                    d.w.0,
                    a,
                    d.y.0,
                    b,
                    d.conv.0,
                    algo,
                    scratch,
                    candidate.workspace,
                    beta,
                    d.x.0,
                    out,
                ),
                Algorithm::Weight(algo) => api::cudnnConvolutionBackwardFilter(
                    handle.0,
                    alpha,
                    d.x.0,
                    a,
                    d.y.0,
                    b,
                    d.conv.0,
                    algo,
                    scratch,
                    candidate.workspace,
                    beta,
                    d.w.0,
                    out,
                ),
            }
        };
        if unsupported(result) {
            return Ok(false);
        }
        status(result)?;
        Ok(true)
    }
}

#[derive(Debug)]
pub(super) struct Handle {
    raw: RawHandle,
    plans: HashMap<Signature, (Option<Plan>, u64)>,
    sequence: u64,
    workspace: Option<Buffer>,
}

// SAFETY: the CUDA device retains its stream and locks the handle for
// every call; descriptors and scratch buffers belong to that handle.
unsafe impl Send for Handle {}

pub(crate) fn convolution(
    lhs: (&CudaStorage, &Layout),
    rhs: (&CudaStorage, &Layout),
    direction: Direction,
    shapes: [[usize; 4]; 3],
    options: ConvOptions<2>,
    channels_last: bool,
) -> Result<Option<(CudaStorage, Shape)>> {
    if !available() {
        return Ok(None);
    }
    let device: &CudaDevice = lhs.0.device();
    let dtype = lhs.0.dtype();
    if rhs.0.dtype() != dtype || !device.same_context(rhs.0.device()) {
        return Err(Error::DeviceMismatch);
    }
    let Some(signature) = Signature::new(direction, shapes, options, dtype, channels_last) else {
        return Ok(None);
    };
    device
        .context()
        .bind_to_thread()
        .map_err(super::cuda_error)?;
    let mut slot = device
        .cudnn
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if slot.is_none() {
        *slot = Some(Handle {
            raw: RawHandle::new(device)?,
            plans: HashMap::new(),
            sequence: 0,
            workspace: None,
        });
    }
    let handle = slot.as_mut().expect("initialized cuDNN handle");
    handle.sequence = handle.sequence.saturating_add(1);
    if !handle.plans.contains_key(&signature) {
        if handle.plans.len() == CACHE_LIMIT
            && let Some((&oldest, _)) = handle.plans.iter().min_by_key(|(_, entry)| entry.1)
        {
            handle.plans.remove(&oldest);
        }
        let plan = Plan::choose(&handle.raw, signature)?;
        handle.plans.insert(signature, (plan, handle.sequence));
    }
    let (plan, last_use) = handle
        .plans
        .get_mut(&signature)
        .expect("cached convolution plan");
    *last_use = handle.sequence;
    let Some(plan) = plan else {
        return Ok(None);
    };
    let [x, w, y] = shapes;
    let (lhs_shape, rhs_shape, output) = match direction {
        Direction::Forward => (x, w, y),
        Direction::Input => (w, y, x),
        Direction::Weight => (x, y, w),
    };
    let physical = |[n, c, h, w]: [usize; 4]| {
        if channels_last {
            [n, h, w, c]
        } else {
            [n, c, h, w]
        }
    };
    for ((_, layout), expected) in [(lhs, lhs_shape), (rhs, rhs_shape)] {
        if layout.dims() != physical(expected) {
            return Err(Error::ShapeMismatchBinary {
                lhs: layout.dims().to_vec(),
                rhs: physical(expected).to_vec(),
            });
        }
    }
    let shape = Shape::from(physical(output));
    let count = checked_len(&shape, dtype)?;
    let (lhs, rhs) = (lhs.0.dense(lhs.1, device)?, rhs.0.dense(rhs.1, device)?);
    // SAFETY: beta = zero; cuDNN writes each output element.
    let result = unsafe { Buffer::for_full_write(device, count, dtype)? };
    let mut execute = |plan: &Plan, candidate: Candidate| -> Result<bool> {
        if candidate.workspace > handle.workspace.as_ref().map_or(0, Buffer::len) {
            // SAFETY: cuDNN uses this allocation as uninitialized scratch.
            handle.workspace =
                Some(unsafe { Buffer::for_full_write(device, candidate.workspace, DType::U8)? });
        }
        let success = plan.run(
            &handle.raw,
            candidate,
            dtype,
            lhs.buffer(),
            rhs.buffer(),
            &result,
            handle.workspace.as_ref(),
        )?;
        if success {
            device.count_kernel();
        }
        Ok(success)
    };

    let success = if let Some(candidate) = plan.selected {
        execute(plan, candidate)?
    } else if signature.policy.benchmark {
        // Opt-in tuning measures up to three heuristic candidates with the
        // real operands. Each candidate gets one untimed warmup.
        let mut best = None;
        for &candidate in plan.candidates.iter().take(3) {
            plan.set_math(candidate)?;
            if !execute(plan, candidate)? {
                continue;
            }
            device.synchronize()?;
            let start = Instant::now();
            if !execute(plan, candidate)? {
                continue;
            }
            device.synchronize()?;
            let elapsed = start.elapsed();
            if best.is_none_or(|(_, previous)| elapsed < previous) {
                best = Some((candidate, elapsed));
            }
        }
        if let Some((candidate, _)) = best {
            plan.set_math(candidate)?;
            plan.selected = Some(candidate);
            execute(plan, candidate)?
        } else {
            false
        }
    } else {
        let mut selected = None;
        for &candidate in &plan.candidates {
            plan.set_math(candidate)?;
            if execute(plan, candidate)? {
                selected = Some(candidate);
                break;
            }
        }
        plan.selected = selected;
        selected.is_some()
    };
    if !success {
        handle.plans.insert(signature, (None, handle.sequence));
        return Ok(None);
    }
    let storage = device
        .wrap(shape.clone(), result)
        .map(CudaStorage::from_buffer)?;
    Ok(Some((storage, shape)))
}
