# rivet-xla

Compile a Rivet `Program` or `FrozenProgram` into a reusable, single-device
OpenXLA executable. The native runtime lives in
[rivet-pjrt](../rivet-pjrt) and uses `ryft-pjrt` 0.0.3. Neither the
Rust crate nor the Python extension needs JAX. See the
[Tensor IR guide](../../docs/tensor-ir.md) for tracing and lowering coverage.

## CPU

CPU FFI handlers check dtype, extents and alignment before borrowing
`BufferRef` inputs. They initialize outputs before exposing `BufferMut`.
LAPACK handlers write directly into PJRT
output buffers. Individual kernels may allocate numerical workspace.

The first build downloads the native Ryft archive. For an offline build set
`RYFT_XLA_SYS_ARCHIVE` to the matching archive before invoking Cargo.
The Python extension includes XLA CPU by default. From the workspace root run

```sh
cargo test -p rivet-xla -j 12 --tests
maturin develop -j 12
python -m pytest -q tests/test_xla.py tests/test_xla_transforms.py
```

```rust
use rivet_core::{DType, Device, Tensor, make_ir};
use rivet_xla::{Result, XlaClient};

fn main() -> Result<()> {
    let x = Tensor::from_vec(vec![2f32, 3.], 2, &Device::Cpu)?;
    let p = make_ir(|xs| xs[0].square(), std::slice::from_ref(x.spec()))?;
    let client = XlaClient::cpu()?;
    let exe = client.compile(&p)?;
    let ys = exe.run(&[x])?;
    assert_eq!(ys[0].to_vec::<f32>()?, [4., 9.]);
    Ok(())
}
```

```python
import rivet as rv

x = rv.Tensor.ones((2, 3))
w = rv.Tensor.ones((3, 4))
program = rv.make_ir(lambda x, w: (x @ w).square(), [x, w])
client = rv.XlaClient.cpu()
exe = client.compile(program)
y = exe(x, w)
assert y.shape == (2, 4)
```

## JIT and compilation caches

Rust `rivet_xla::jit` and Python `@rv.jit` infer the execution target for
each input signature. CPU inputs alone select XLA CPU. CUDA inputs select
their device and must agree on its ordinal. Host tensors have no lowering
target. Call `tensor.cpu()` or `tensor.cuda(index)` before tracing. Use `client.jit` to pin the target and share compiled code
across functions.

Pass resident tensors directly. Complete buffers are borrowed for the call,
views are packed on the same device when necessary, and PJRT outputs are
wrapped as ordinary tensors. Calls with matching Tensor and XlaBuffer specs
share the same specialization. Use `cpu()` to download a result explicitly.

```python
import rivet as rv

@rv.jit
def square(x):
    return x.square()

x = rv.Tensor([2.0, 3.0], dtype="float32", device="cuda:0")
y = square(square(x))
assert y.device == x.device
assert y.cpu().numpy().tolist() == [16.0, 81.0]
```

```python
import rivet as rv

client = rv.XlaClient.cpu()

@client.jit
def energy(x):
    return x.square().sum()

x = rv.Tensor.ones((2, 3))
assert energy(x).numpy() == 6
assert energy(x * 2).numpy() == 24
assert energy.cache_info().hits == 1
assert client.cache_info().misses == 1
assert rv.grad(energy, x).shape == x.shape
```

```rust
use rivet_core::{Device, Tensor};
use rivet_xla::{Result, XlaClient};

fn main() -> Result<()> {
    let client = XlaClient::cpu()?;
    let energy = client.jit(|xs| xs[0].square()?.sum_all());
    let x = Tensor::from_vec(vec![2f32, 3.], 2, &Device::Cpu)?;
    assert_eq!(energy.call(&[x])?.to_vec0::<f32>()?, 13.);
    assert_eq!(client.cache_info().misses, 1);
    Ok(())
}
```

For static results, each JIT function caches a frozen program and its executable by ordered
input shapes, dtypes and devices. Changing values or strides reuses the
same trace. The CPU client may compile an additional executable for a
new physical layout. Pass changing parameters as inputs. Captured tensors
and host decisions are fixed at trace time. After changing a capture, call
`energy.clear_cache()` to force tracing again.

When a CPU result length depends on input values, the concrete JIT call
retraces and evaluates the relevant part of the program to determine the
output shapes. For example, `rv.jit(lambda x: x.argwhere())` can return
different numbers of rows for two inputs of the same shape. This can
synchronize CPU buffers and execute some operations twice. The resulting
plan is specific to that invocation. Repeated shapes can still reuse a
compiled module. For predictable tracing costs, specify static bounds
where the operation permits them, such as `lengths_to_mask(128)`.

Each client caches PJRT executables by SHA-256 of the complete StableHLO
module, including constants. The target and compilation options are fixed
by the client. Rust clones share this cache. Explicit compilation also
uses it. Calling `client.clear_cache()` drops the client's references.
Previously returned executables and existing JIT specializations stay valid.
Clear both caches to force fresh tracing and native compilation.

Both caches live in memory and evict the least recently used entry after
64 keys. `cache_info()` reports hits, misses, ready entries (`size`) and
capacity. A lookup that joins an in-flight build counts as a hit. Failures
can be retried. Clearing resets the corresponding counters.

Calling a JIT function on tracers replays the frozen primitives into the
outer transform. This allows `grad`, `jvp`, `vjp`, `jet`, `make_ir` and
other JIT functions to see the computation. Native compilation is deferred
until concrete execution. Recursive calls while tracing are unsupported.

### Dynamic scalars and static controls

Python `int`, `float` and `bool` arguments passed to `jit` become rank-zero
I64, F64 and U8 operands. During tracing these numbers have weak types.
Broadcast arithmetic with an explicitly typed tensor uses the tensor dtype,
except that a floating argument combined with an integer stays floating.
For example, the same integer can update an I32 counter and scale F32 data.
Pass an explicit rank-zero Tensor to require its declared dtype.

```python
import rivet as rv

@rv.jit(static_argnames="axis")
def weighted_sum(x, weight, *, axis):
    return (x * weight).sum(axis)

x = rv.Tensor.ones((2, 3))
weighted_sum(x, 0.5, axis=0)
weighted_sum(x, 0.25, axis=0)
assert weighted_sum.cache_info().compilations == 1
weighted_sum(x, 0.25, axis=1)
assert weighted_sum.cache_info().last_miss == "static_argument"
```

Use `static_argnums` for positional controls, including negative Python
indices, or `static_argnames` for named controls. A static argument is a
boolean, signed 64-bit integer, float, string, None or tuple of these values.
It participates in the trace key and stays available for host decisions.
Literal constants inside the function stay in the traced program.
The `run_buffers` API accepts only device buffers.

```rust
use rivet_core::{Device, Tensor};
use rivet_xla::{jit_with_options, JitOptions};

fn example() -> rivet_core::Result<()> {
    let f = jit_with_options(
        JitOptions { static_argnums: vec![2], ..Default::default() },
        |args| {
            let mut x = args[0].tensor()?.clone();
            for _ in 0..args[2].static_int()? {
                x = x.broadcast_mul(args[1].tensor()?)?;
            }
            Ok(x)
        },
    );
    let x = Tensor::from_slice(&[2f32], (1,), &Device::Cpu)?;
    let y = f.call(&[x.into(), 0.5.into(), 2.into()])?;
    assert_eq!(y.to_vec::<f32>()?, [0.5]);
    Ok(())
}
```

`cache_info().compilations` counts successful cache builds since the last
clear. The function cache counts stored specializations, while the client
cache counts PJRT executable builds. `last_miss` compares against the most
recent key and can report changes in shape, dtype, device, static arguments,
weak type or input structure. Cache hits leave it unchanged.

### Combining stages in one PJRT execution

Executables from `compile` and `compile_frozen` retain the Rivet plan and
its captures. Calling them with tracer tensors replays their primitives
inside the outer transform. Wrap the complete expression in one JIT to
avoid submitting each stage separately. For new code, writing the entire
expression directly inside `jit` also avoids compiling individual stages.

```python
import rivet as rv

client = rv.XlaClient.cpu()
x = rv.Tensor.ones((64, 64)).to_device("cpu")
square = client.compile(rv.make_ir(lambda t: t.square(), x))
step = client.jit(lambda t: square(t) + t)
before = client.thread_execute_count()
y = step(x)
assert client.thread_execute_count() - before == 1
```

In Rust, use `client.jit(|xs| square.run(xs)?[0].add(&xs[0]))` and
`XlaClient::thread_execute_count()`. The count includes successful PJRT
Execute submissions across clients and devices on the calling thread.
A single submission can run several kernels. Data-dependent shape tracing
may execute extra work. Standalone StableHLO executables and buffer calls
require concrete operands.

To compile a VJP, apply the pullback inside the function and return its
tensor results. Pass the cotangent as an input so its values can change
without retracing.

```python
import rivet as rv

@rv.jit
def pull_square(x, cotangent):
    y, pull = rv.vjp(lambda t: t.square(), x)
    return y, pull(cotangent)

x = rv.Tensor([2.0, 3.0], dtype="float32", device="cpu")
y, dx = pull_square(x, x.ones_like())
assert dx.cpu().numpy().tolist() == [4.0, 6.0]
```

## Standalone StableHLO

Use `client.compile_stablehlo(&text)?` in Rust or the following Python
API for a trusted MLIR module with a static `@main` function.

```python
import rivet as rv

x = rv.Tensor([2.0, -3.0], dtype="float32")
text = rv.make_ir(lambda t: (t.square(), t.sum()), x).stablehlo_ir()
exe = rv.XlaClient.cpu().compile_stablehlo(text)
squares, total = exe(x)
assert total.numpy() == -1.0
```

PJRT compiles the text directly. Rivet reads the compiled HLO host
signature to determine argument and result shapes and element types.
Inputs must have dense row-major parameter layouts. Rivet packs views
before upload. Dynamic shapes, nested tuples and element types without
a Rivet equivalent are unsupported.

Text carries no Rivet device or Python container metadata. This entry
point uses CPU tensors even when execution targets CUDA. Python returns
one tensor for a single result and a flat tuple otherwise. Use `compile`
with a Rivet program to preserve device and container information.

## Static lowering rules

Each direct `ir(...)` declaration in `define_ops!` requires a matching
`lowering(...)`. The macro implements `LoweringRule` on the typed primitive
and records the policy and lowering function in `Primitive::lowering`.
Captures, composites without a direct IR operation and effectful operations
have no independent lowering.

The policy selects one of three strategies. `StableHlo` emits the core
instruction, with shape and layout adjustments where needed.
`Decomposition` builds an expression from multiple instructions.
`VendorFfi` emits a target-specific PJRT custom call. Platform libraries
and parameterized CPU slice adapters share this strategy and registry.

```rust
use rivet_core::{DType, Device, LoweringContext, LoweringStrategy, OpId};

let cpu = LoweringContext::for_location(Device::Cpu);
let div = OpId::Div.primitive();
assert_eq!(div.lowering_strategy(cpu, DType::F32, false), Some(LoweringStrategy::StableHlo));
assert_eq!(div.lowering_strategy(cpu, DType::I64, false), Some(LoweringStrategy::StableHlo));
```

```python
import rivet as rv

op = rv.Primitive("div")
assert op.lowering_rule == rv.Tensor.op_info("div")["lowering_rule"]
assert op.lowering_strategy(target="cpu", dtype="float32") == "stablehlo"
assert op.lowering_strategy(target="cpu", dtype="int64") == "stablehlo"
assert op.lowering_strategy(target="portable", dtype="int64") == "stablehlo"
plan = op.lowering_plan(target="cpu", dtype="int64")
assert plan["ffi_target"] is None
```

The query uses the first input dtype and defaults in Python to CPU, float32
and graph execution. Both `eager=True` and `eager=False` resolve the
same policy. Eager and JIT compilation share the StableHLO exporter.
A missing rule or an unavailable target policy returns `None`. Check
`supported_dtypes` separately for device support. Metadata operations may run
outside the compiler.

The Rust method `Primitive::lowering_plan` returns the strategy and, for
FFI, its versioned callback symbol. Both eager compilation and graph
export resolve this plan before emitting a primitive. Device capability
queries read the same static registrations. For example,
`lowering(StableHlo shared(all))` on `div` makes both integer and
floating-point inputs available on CPU and CUDA.
An explicit CPU dtype group overrides the shared set for CPU execution.
The arrow in `lowering(VendorFfi shared(linalg) => factor(getrf))`
binds the factorization emitter and the CPU and CUDA GETRF targets.

## Lowering targets and vendor FFI

Both traced and frozen programs export portable StableHLO by default.
Select a target explicitly in Rust with
`program.stablehlo_ir_with(LoweringContext { target: LoweringTarget::Cpu })?`.
In Python, `program.stablehlo_ir(target="cpu")` accepts `"cpu"`, `"cuda"`
or `"portable"`. Eager PJRT operations and JIT choose the execution target
automatically. Compiling exported text preserves its original lowering.

CPU lowering prefers standard StableHLO. Convolutions use `convolution`,
pooling uses `reduce_window`, contractions use `dot_general` and Fourier
transforms use `fft`. Rivet composes these and simpler operations for
transposed convolutions, STFT, scaled matrix updates, layer and RMS
normalization, masked reductions and NaN-aware reductions. These graphs
can be compiled without calling back into Rivet for each operation.

## Built-in operations and vendor FFI

`rivet_core::VendorFfiRegistration::all()` enumerates direct primitive
bindings. Each entry provides `target(LoweringTarget)` and an optional
slice adapter name. Python exposes the same symbols through
`Tensor.vendor_ffi_registry(target="cpu")` and the per-device
`vendor_ffi_target` and `vendor_kernel` fields in `Tensor.op_info`.
These queries describe export targets independently of installed plugins.

```python
import rivet as rv

assert rv.Tensor.vendor_ffi_registry()["qr"] == "rivet_cpu_geqrf_v1"
assert rv.Tensor.vendor_ffi_registry(target="cuda")["qr"] == "rivet_cuda_geqrf_v1"
assert rv.Tensor.vendor_ffi_registry(target="portable") == {}
```

Use `lowering(VendorFfi kernel(adapter), cpu_all)` for a CPU-only slice
adapter accepting every dtype. The row-major call passes packed operation
parameters and validates input arity, dtype, output shapes and disjoint
buffers before writing results. Factorizations use the matrix ABI and
select column-major layouts where required by cuSOLVER. Client-supplied
custom handlers are registered separately from primitive bindings.

Indexing uses gathers and scatters. Ordered selection uses a stable sort
and slices, including for top-k. Equal keys keep input order and NaNs
sort last. Mask compaction uses prefix sums and gathers. Counts and
histograms accumulate with scatter. Floating-point sums can vary in
the last bits with accumulation order. Resize and adaptive pooling
derive sampling positions from static geometry during compilation.

Solve, inverse and determinant use a partial-pivoting loop. Solve and
inverse finish with a triangular solve. On an eager failure, Rivet may
read the input to recover the failing pivot. LU, QR, SVD and Eigh
retain platform-specific vendor calls.

## Standard linear algebra operations

CPU, CUDA and portable exports use `stablehlo.triangular_solve` and
`stablehlo.cholesky` for float32 and float64. XLA selects the implementation.
Re-export graphs that reference the removed TRSM or POTRF custom calls.

Triangular solves broadcast the batch dimensions and reshape vector
right-hand sides. Non-unit solves check the diagonal for zeros. Cholesky
reads the lower triangle and checks that the factor has a positive diagonal.
These checks share one status result per graph. On failure, eager execution
recovers the failing diagonal or minor for the typed Rust error. If XLA
rejects a Cholesky factor, eager diagnostics run LAPACK on a host copy
to identify the minor. This diagnostic never supplies the operation result.

## Vendor FFI

Matmul continues to use XLA Dot. Standalone CUDA modules can explicitly
call `rivet_cuda_gemm_v1` (FFI v4) with two row-major rank-two matrices
of the same float32 or float64 dtype and a row-major result. See the
[executable GEMM example](../../tests/test_xla.py) for layout attributes.

For additional native targets, use `client.register_cpu_handler(name, capsule)`
or `client.register_cuda_handler(name, capsule)`
in Python before compiling a module. Supply a trusted XLA FFI v4 entry point
in an unnamed capsule or a capsule named `xla._CUSTOM_CALL_TARGET`. Rivet
retains the capsule for the life of the process. Keep the supplying shared
library loaded as well. See [rivet-pjrt](../rivet-pjrt) for the Rust API.

### Dense factorizations

PJRT CPU and PJRT CUDA accept rank-two float32 and float64 inputs.
The CPU target emits typed custom calls with row-major results. For an
`m × n` input, let `k = min(m, n)`.

| Tensor method | CPU routine | Outputs |
| --- | --- | --- |
| `lu()` | GETRF | P (m × m), L (m × k), U (k × n) with A = P L U |
| `qr()` | GEQRF and ORGQR | Q (m × k), R (k × n) |
| `svd()` | GESVD | U (m × k), descending singular values (k), Vt (k × n) |
| `eigh()` | SYEV | Ascending eigenvalues and column eigenvectors |

Eigh reads the lower triangle. CUDA uses cuSOLVER
GETRF, GEQRF with ORGQR, GESVD and SYEVD. Wide SVD operates on the
transpose and swaps the vector outputs. The CUDA handlers run on the
PJRT stream with per-thread, per-context library handles. A small NVRTC
kernel packs triangular factors and permutations on the device. Each
nonempty factorization waits on its stream to check one or two cuSOLVER
status integers. Factor matrices remain resident on the GPU.

For the four vendor factorizations, select
`program.stablehlo_ir(target="cpu")` or `program.stablehlo_ir(target="cuda")`.
Compile the resulting text on the matching client.

```python
import rivet as rv

a = rv.Tensor([[0., 1.], [2., 3.]], dtype="float64", device="cpu")
p, lower, upper = rv.jit(rv.linalg.lu)(a)
reconstructed = p @ lower @ upper
```

JVP, VJP and Jet use local derivatives. LU treats the permutation as
constant and requires stable pivots and a nonsingular leading U block.
QR assumes full column rank in the leading k columns. SVD assumes distinct
positive singular values and Eigh assumes distinct eigenvalues. Changes of
basis, sign or pivot selection can make derivatives discontinuous.

### CPU GEMM benchmark

```sh
cargo bench -j 12 -p rivet-core --bench xla_gemm
taskset -c 2 cargo bench -j 12 -p rivet-core --bench xla_gemm
```

The benchmark compares a benchmark-only CBLAS SGEMM custom call with
`stablehlo.dot_general`. Both use the same resident PJRT buffers. Each
process checks output equality, warms up both paths five times and takes
31 synchronized samples per path with alternating order. Timing includes
launch and completion and excludes compilation and transfers.

Median latency in microseconds across three runs on an Intel Core Ultra 7
270K Plus with single-threaded OpenBLAS. The single-core run pins the
process to logical CPU 2. The default run allows XLA to use all 24 cores.

| M × K × N | Pinned BLAS | Pinned Dot | Default BLAS | Default Dot |
| --- | ---: | ---: | ---: | ---: |
| 64 × 64 × 64 | 5.78 | 9.07 | 10.09 | 13.17 |
| 256 × 256 × 256 | 222.95 | 346.66 | 360.69 | 114.08 |
| 512 × 512 × 512 | 1740.62 | 1875.37 | 1727.54 | 167.43 |
| 1024 × 1024 × 1024 | 13647.35 | 13973.62 | 13593.81 | 896.17 |
| 128 × 768 × 3072 | 4062.07 | 4361.67 | 3970.31 | 310.10 |

XLA Dot remains the default. The crossover depends on the matrix shape,
CPU affinity and BLAS threading configuration.

## CUDA 13 on Linux

Enable `cuda-13` for both eager and compiled CUDA execution.

Use `XlaClient::cuda_device_count()?` or `rv.XlaClient.cuda_device_count()`
to query PJRT. The result is zero when CUDA support is disabled. Plugin
initialization failures propagate to the caller. Python's
`rv.cuda.is_available()` queries the same PJRT plugin.

The plugin is loaded lazily. Ryft records
the plugin path at build time. If the build cache is unavailable on the
target host, set `PJRT_PLUGIN_CUDA_13_LIB` to the matching plugin shared
library before starting the process.

The linear algebra handlers dynamically load cuBLAS, cuSOLVER and NVRTC.
The plugin requires the CUDA 13.4 runtime libraries including
`libnvrtc-builtins.so.13.4`, cuDNN 9, NCCL 2 and the other dependencies
listed in the [Ryft native build guide](https://docs.rs/crate/ryft-xla-sys/0.0.3).
Ensure the dynamic loader can find them. On a machine with CUDA 13.5
and Python NVIDIA wheels, the following setup adds NVRTC 13.4 in an
isolated directory without replacing the environment's existing NVRTC.
The helper adds library paths and selects the 13.4 bindings for CUDA builds.
Source it in each new shell before starting Rust or Python.

```sh
source .venv/bin/activate
uv pip install --target .venv/rivet-xla --no-deps nvidia-cuda-nvrtc==13.4.92
source crates/rivet-xla/cuda-env.sh
cargo test -p rivet-xla -j 12 --features cuda-13 --tests
maturin develop -j 12 --features cuda-13
python -m pytest -q tests/test_xla.py tests/test_xla_transforms.py
```

```python
import rivet as rv

client = rv.XlaClient.cuda(0)
x = rv.Tensor.ones((2, 3))
program = rv.make_ir(lambda x: x.sin().square(), x)
exe = client.compile_frozen(program.freeze())
y = exe.run_buffers(client.put(x))
assert y.device == "cuda:0"
assert y.to_tensor().device == "cpu"
```

In Rust use `XlaClient::cuda(0)?`. The index is the local CUDA ordinal.
With CPU signatures, `run` executes on the GPU and returns CPU tensors.
Use XLA tensors or `run_buffers` to keep results on the GPU.

## Tensor devices and storage

Device equality and JIT specialization use the PJRT device and ordinal.

| Python device | Rust device | Host access |
| --- | --- | --- |
| `cpu` | `Device::Cpu` | Yes |
| `cuda:0` | `Device::Cuda(0)` | Via `cpu()` |

On `cpu`, a host writer fills the aligned allocation directly and the
first compiled operation caches the uploaded buffer. Results can stay
on PJRT until the first host read. Exclusive mutation discards the
cached PJRT snapshot. Construct tensors on the target
device, or transfer them explicitly with `to_device`.

### CPU dispatch

The shared CPU client uses asynchronous dispatch by default. For workloads
that wait after every small operation, try synchronous dispatch with
`XlaClient::set_cpu_async_dispatch(false)?` in Rust or
`rivet.XlaClient.set_cpu_async_dispatch(False)` in Python before the first
XLA CPU operation. This setting covers eager and JIT execution across the
process. Repeating the same choice succeeds. Changing it requires a new
process. CUDA is unaffected. Synchronous dispatch can reduce overlap between
host and device work. Keep explicit synchronization when measuring latency.

### Primitive dispatch

Rust and Python tensor methods dispatch after active transformations have
handled their tracers. CPU and CUDA use PJRT.
On PJRT, arithmetic such as `x.square()`, `x.matmul(&w)` and `x.sum_all()`
can run directly. On a cache miss, Rivet infers the output and builds a
one-step plan without opening a JIT trace. It uses the same StableHLO
lowering and verification as JIT, then compiles and runs through PJRT.

The shared lowering handles comparisons and uint8 masks, integer bitwise
operations, floating-point math and activations, statistical reductions
and inclusive scans. For example, `var_mean` returns two tensors and
`cummax` returns values and int64 indices. Ties select the first index,
including the first NaN. JIT also lowers `zeros_like`, `ones_like` and
`full_like` to typed constants, including inside derivative traces.

CPU, CUDA and portable export share [integer lowerings](../rivet-core/src/ir/hlo/integer.rs)
for division, remainders, affine maps, decimal rounding, closeness and
means. Division truncates toward zero. Floor division rounds down, and
`remainder` takes the sign of the divisor while `fmod` takes the sign of
the dividend. The signed minimum divided by -1 wraps to the minimum.
Rounding uses ties to even. Means accumulate in i64 when the reduction
width permits it. Otherwise the reducer sums signed digits separately
and carries the remainder during division to avoid losing low bits.
A fully masked integer group has mean zero.

The [power decomposition](../rivet-core/src/ir/hlo/power.rs) squares and
multiplies in the integer base dtype so overflow wraps. Floating bases
use f64 powers with integer parity and subnormal result handling.
The [statistics decomposition](../rivet-core/src/ir/hlo/reduction.rs)
shares centered reductions across variance, standard deviation and their
paired means. Both decompositions support CPU, CUDA and portable export.
Re-export older modules that call the removed host symbols for these
operations.

### Runtime checks in exported graphs

A checked graph has the MLIR module name `@rivet_checked_v1`. Its last
physical result is one scalar `tensor<i32>`.

| Code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Division by zero |
| 2 | Integer rounding overflow |
| 3 | Negative exponent with an integer base |
| 4 | Exponent outside signed 32-bit range with a floating base |
| 5 | Zero diagonal in a non-unit triangular solve |
| 6 | Matrix is not positive definite |
| 7 | Index out of bounds or invalid repeat count |
| 8 | Zero pivot during solve or inverse |
| 9 | Invalid quantization scale |
| 10 | Invalid zero point |
| 11 | Nonfinite quantization input |
| 12 | Invalid sampling weight |
| 13 | Insufficient positive sampling weights |
| 14 | Invalid class label |
| 15 | Negative sequence length |
| 16 | Sequence exceeds mask width |
| 17 | Label outside the dense bin range |
| 18 | Histogram edges coincide |
| 19 | Data-dependent extent differs from the specialization |

The graph retains the first failing check in program order. It substitutes a safe
divisor before dividing. No callback is required. A known nonzero scalar
divisor needs no readback.

Rivet PJRT clients validate the status type, read the status once per
checked execution and exclude it from public results, including for
donated buffers and recompiled StableHLO text. Inspect
`XlaExecutable::has_runtime_checks()` in Rust or
`executable.has_runtime_checks` in Python. A checked dispatch waits for
this scalar, even on CUDA. Ordinary programs retain asynchronous
dispatch. External StableHLO consumers must check the last result
before using the other outputs. Preserve the reserved module name
when round-tripping through MLIR with Rivet.

The condition of `where_cond` must
be uint8 for every data dtype.
Use valid shift counts in the range from zero to the integer bit width
exclusive. Compiled programs do not check dynamic counts on the host.

The process-wide primitive cache holds up to 64 ready executables. Keys
include the operation, ordered input shapes, dtypes, devices and exact
parameters, including scalar bits, reduction axes and variance correction.
CPU physical view programs also key on backing shape and strides.
Sliding views pass their element offsets as runtime scalars, including
offset zero. Dense windows of imported Host memory with 64-byte aligned
boundaries can bind directly to logical arguments. These rules also apply
to generated CPU JIT programs. Different tensor values reuse the same
executable. The cache retains no input
or result buffers. Concurrent requests for a key share compilation.
Failed builds can be retried without displacing a ready executable.

Rust exposes `XlaClient::primitive_cache_info()` and
`XlaClient::clear_primitive_cache()`. The corresponding Python methods are
`rv.XlaClient.primitive_cache_info()` and `rv.XlaClient.clear_primitive_cache()`.
Clearing resets the counters for all devices and leaves client JIT caches,
view packing programs and existing result tensors intact.

Use `x.device().supports(OpId::Matmul, x.dtype())` in Rust or
`x.supports("matmul")` in Python to query support. Shapes and additional
operands are checked at execution. Unsupported kernels return an error.
Use explicit transfers to change devices. Use a matching JIT client to
compile several operations together.

```python
import rivet as rv

client = rv.XlaClient.cuda(0)
x = rv.Tensor([2.0, 3.0], dtype="float32", device=client.device)
assert x.supports("square")
y = x.square().square()
assert y.device == "cuda:0"
assert y.same_storage(client.put(y).to_device_tensor())
assert y.cpu().numpy().tolist() == [16.0, 81.0]
```

```rust
use rivet_core::{Device, Tensor};
use rivet_xla::{Result, XlaClient};

fn main() -> Result<()> {
    let client = XlaClient::cpu()?;
    let x = Tensor::from_slice(&[2f32, 3.], 2, &Device::Cpu)?;
    let square = client.jit(|xs| xs[0].square());
    let y = square.call(&[x])?;
    assert_eq!(y.device(), &Device::Cpu);
    let alias = Tensor::from_pjrt_buffer(y.pjrt_buffer()?.clone())?;
    assert!(alias.same_storage(&y));
    assert_eq!(y.cpu()?.to_vec::<f32>()?, [4., 9.]);
    Ok(())
}
```

On CUDA, PJRT controls the physical layout. Rust reports `StorageLayout::Opaque`
and Python reports `tensor.storage_layout == "opaque"`. Strides and offsets
index the logical row-major sequence. They cannot be used for pointer access.

JIT calls and executables share matching complete buffers. Explicit
`client.put` copies CPU inputs so the uploaded buffer can be donated.
Generated CPU programs specialize on physical input shapes, strides
and offsets. The view and its consumers execute in one PJRT launch.
Standalone modules and CUDA use a separate cached program to pack views.
Dense ranges and permutations use reshape, slice and transpose.
General strides, including broadcasts and overlapping windows, use gather.
Rust's `pjrt_buffer()` borrows only an exact buffer. Use `to_pjrt_buffer()`
to share or materialize a view.

On the same PJRT device, `copy()` preserves the backing shape and view,
`force_contiguous()` packs logical elements and dtype conversion can pack
and convert together. These operations keep tensor data on the device.
Use `cpu()` for NumPy or mutable host access. Rust's
`try_into_exclusive()` requires unique host-accessible CPU storage and provably
non-overlapping elements. `supports_exclusive()` checks only the backend
and layout. For `cpu`, Rust's `ExclusiveTensor::copy_from_tensor` and
Python's `ExclusiveTensor(t)` create a private copy. Updates invalidate cached PJRT buffers.
Aliases of the original tensor remain unchanged.

Host scalar queries such as `all_close` synchronize their operands. Keep
these queries, exclusive updates and mutable generators outside traces.

## Data-dependent outputs on CPU and CUDA

For `argwhere`, `nonzero`, `mask_select`, boolean indexing,
`unique_with_counts`, tensor repeat counts, `bincount` and
`lengths_to_mask`, Rivet measures unresolved extents on the host. This
synchronizes the operand that determines the size. Eager dispatch includes
the resolved output specs in its primitive cache key. Different values
with the same extents can reuse the executable.

A concrete CPU or CUDA JIT call traces again when a size depends on input values.
It evaluates the subgraph producing the shape operand, then compiles a
static PJRT program or reuses the cached module. Subgraphs may execute
again in the compiled program. Use explicit bounds where possible to
avoid synchronization and recompilation. Standalone IR and nested traces
still require resolvable shapes.

## Explicit random state on CPU and CUDA

`Tensor.rng_state(seed)` stores all 64 bits of a SplitMix64 stream in a
scalar int64 tensor. Each draw returns samples and the next state. Pass
the state as a regular argument to reuse a compiled graph across seeds.
Reusing the same state reproduces the same draw, including when the
samples determine an output length.

```python
import rivet as rv

@rv.jit
def choose(state, x):
    mask, state = state.rng_randint(0, 2, x.shape, dtype="uint8")
    return x.mask_select(mask), state

state = rv.Tensor.rng_state(42, device="cpu")
x = rv.Tensor.ones((8,), device="cpu")
first, state = choose(state, x)
second, state = choose(state, x)
```

```rust
use rivet_core::{DType, Device, Tensor};

fn main() -> rivet_core::Result<()> {
    let state = Tensor::rng_state(42, &Device::Cpu)?;
    let (x, state) = state.rng_rand(8, DType::F32)?;
    let (mask, _next) = state.rng_randint(0, 2, x.shape(), DType::U8)?;
    let _selected = x.mask_select(&mask)?;
    Ok(())
}
```

Both APIs also expose `rng_randn`, `rng_randperm`, `rng_multinomial` and
`rng_categorical`. For a draw matching another tensor, pass its shape and
dtype to `rng_rand` or `rng_randn`. The state and weights must share a
device. The StableHLO graph implements SplitMix64, bounded rejection
sampling and Fisher-Yates shuffling. The state records the consumed
draws. Transcendental functions and floating-point reductions can
produce small numerical differences across targets. The existing eager generator API synchronizes the
next state before advancing the caller's stream.

## Device-resident PJRT buffers

Use `put` once and pass the returned immutable `XlaBuffer` to
`run_buffers` on a compiled executable or a JIT function. Calls return device buffers as soon as PJRT
accepts the work. You can immediately feed these buffers to the next call.
`to_tensor()` waits and downloads the result to a CPU tensor.

```python
import rivet as rv

client = rv.XlaClient.cuda(0)
x = rv.Tensor([2.0, 3.0], dtype="float32")
square = client.compile(rv.make_ir(lambda t: t.square(), x))
reduce_sum = client.jit(lambda t: t.sum())

buf = client.put(x)
squares = square.run_buffers(buf)
total = reduce_sum.run_buffers(squares)
assert total.device == "cuda:0"
assert total.to_tensor().numpy() == 13
```

```rust
use rivet_core::{Device, Tensor, make_ir};
use rivet_xla::{Result, XlaClient};

fn main() -> Result<()> {
    let client = XlaClient::cuda(0)?;
    let x = Tensor::from_vec(vec![2f32, 3.], 2, &Device::Cpu)?;
    let program = make_ir(|xs| xs[0].square(), std::slice::from_ref(x.spec()))?;
    let square = client.compile(&program)?;
    let reduce_sum = client.jit(|xs| xs[0].sum_all());
    let squares = square.run_buffers(&[client.put(&x)?])?;
    let total = reduce_sum.run_buffers(&squares)?;
    assert_eq!(total[0].to_tensor()?.to_vec0::<f32>()?, 13.);
    Ok(())
}
```

The same calls work with a CPU client. A buffer's spec reports its actual
device. Compiled programs check shape, dtype and PJRT target even when the
original tensor signature uses CPU storage. JIT traces using the buffer's
device, so a CUDA buffer and a CPU tensor have separate specializations.
Inputs can be reused across calls and survive cache eviction.

For raw native-endian, row-major host data, use
`client.put_bytes(data, shape, dtype)` and `buffer.to_bytes()`.
These methods can be combined with `compile_stablehlo` and `run_buffers`
without constructing a Rivet Tensor. The client device is available as
`client.device` in Python and `client.device()` in Rust.

### CPU output reuse

Rivet-generated CPU executables can write results of 64 KiB through 64 MiB
into PJRT allocations recycled from earlier calls. A private destination
argument carries the output alias. It is never read by the computation.
Only the final owner of a successfully completed result can return it to
the pool. Dropping an unfinished result does not wait for it. The pool
matches shape and dtype, evicts the oldest idle buffers first, and is
shared across CPU clients, threads, eager calls and JIT specializations.

The default idle storage budget is 64 MiB. It excludes live arrays, compiler
temporaries and memory retained by the system allocator. Changing the budget
does not invalidate existing tensors. Zero releases the pool and disables
retention. CUDA and the process allocator are unaffected.

```python
import rivet as rv

rv.XlaClient.set_cpu_pool_capacity(32 * 1024 * 1024)
print(rv.XlaClient.cpu_pool_info())
```

Rust exposes `XlaClient::set_cpu_pool_capacity(bytes)` and
`XlaClient::cpu_pool_info()`. The snapshot reports `capacity_bytes`,
`cached_bytes`, cumulative destination `hits` and `misses`, and `donations`
for submitted input donors. A donation permits reuse without guaranteeing
the compiler will choose it. Use `bench/profile_pjrt_buffers.py` on Linux
to compare elapsed time, page faults and pool activity.

For a standalone CPU module, Rivet may donate a private packed view of
at least 64 KiB at its last use. Generated CPU programs borrow physical
inputs directly. Each unique temporary must
match a separate output by shape and dtype. A borrowed device tensor
remains valid even if the caller currently holds its only reference.
Inside a compiled function XLA handles intermediate lifetimes and fusion.
Across calls, use explicit donation for state that your code owns.

### Readiness and donation

`is_ready()` polls an XLA tensor or buffer. `block_until_ready()` waits for
its producer and reports deferred errors without copying data to the host.
In Python it returns the same object. Use `client.synchronize()` to wait for
all earlier launches on that PJRT device, including results already dropped.
For independent submissions, use `rv.block_until_ready(outputs)` before
stopping the clock. It accepts a tensor or flat tuple/list of tensors
and returns the original object. In Rust use
`Tensor::block_until_ready_many(&outputs)?`. The group wait checks every
producer, including views, and reports the first error in input order.
It does not drain unrelated PJRT work. Waiting on the last output alone
suffices only when it depends on every earlier result.

```python
outputs = [step(x) for x in inputs]
rv.block_until_ready(outputs)
```

To compare batch waits with a Python loop, run
`bench/profile_pjrt_fences.py --dispatch async --depths 16 --wait batch`
and repeat with `--wait loop`. The default `--wait device` drops each result
immediately and measures a device barrier instead.

By default all inputs remain usable. To let XLA overwrite a buffer, pass
its zero-based index in `donate_argnums` on a JIT or compiled executable.

```python
import rivet as rv

client = rv.XlaClient.cpu()
step = client.jit(lambda state, delta: state + delta)
host = rv.Tensor([1.0, 2.0], dtype="float32")
state, delta = client.put(host), client.put(host)
for _ in range(10):
    state = step.run_buffers(state, delta, donate_argnums=(0,))
state.block_until_ready()
assert state.to_tensor().numpy().tolist() == [11.0, 22.0]
```

The equivalent Rust call is `step.run_buffers_donating(&mut inputs, &[0])?`.
Check `inputs[0].is_donated()` after the call. Both APIs require unique
ownership of each donor. A live tensor view, buffer clone or repeated
argument prevents donation. Each donor must have a distinct output with
the same shape and dtype. Rivet matches these in input and output order.
Validation and compilation failures preserve the inputs. At launch the
donor handle becomes unusable even if execution later fails. The compiler
decides whether the allocation can be reused. Other inputs stay valid.

Each donation set has a separate cached executable with input/output
aliases. Standalone MLIR requires a plain `func.func @main(...)` signature
with flat tensor arguments and no existing argument attributes. Donation
is explicit on `XlaBuffer` calls. Ordinary tensor calls preserve their inputs.

## Execution contract

- Compilation verifies the static signature and lowers through StableHLO.
  Unsupported operations fail at compile time. Keep the executable for reuse.
- Calls require matching input shapes, dtypes and devices. Rivet executables
  replay their plan on tracers. Standalone MLIR requires concrete inputs.
  Python preserves single, tuple and list results. Rust returns flat vectors
  in signature order.
- Matching XLA tensor signatures reuse PJRT buffers directly and may
  return pending results. Host reads wait for the download. CPU
  inputs reuse cached uploads or pack views as needed. Cross-GPU transfers stage through host memory.
- Each platform initializes a shared client once per process. GPU allocation
  grows on demand with a BFC memory fraction of 0.75. A failed initialization
  is cached for that process. Restart after correcting plugin paths.
