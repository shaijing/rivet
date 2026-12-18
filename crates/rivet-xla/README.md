# rivet-xla

Compile a Rivet `Program` or `FrozenProgram` into a reusable, single-device
OpenXLA executable. The native runtime uses `ryft-pjrt` 0.0.3. Neither the
Rust crate nor the Python extension needs JAX. See the
[Tensor IR guide](../../docs/tensor-ir.md) for tracing and lowering coverage.

## CPU

The first build downloads the native Ryft archive. For an offline build set
`RYFT_XLA_SYS_ARCHIVE` to the matching archive before invoking Cargo.
The Python extension keeps XLA optional. From the workspace root run

```sh
cargo test -p rivet-xla -j 12 --tests
maturin develop -j 12 --features xla
python -m pytest -q tests/test_xla.py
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

## CUDA 13 on Linux

Use the Rust feature `cuda-13` or the Python feature `xla-cuda-13`, which
also enables Rivet CUDA tensors. The plugin is loaded lazily. Ryft records
the plugin path at build time. If the build cache is unavailable on the
target host, set `PJRT_PLUGIN_CUDA_13_LIB` to the matching plugin shared
library before starting the process.

The plugin requires the CUDA 13.4 runtime libraries including
`libnvrtc-builtins.so.13.4`, cuDNN 9, NCCL 2 and the other dependencies
listed in the [Ryft native build guide](https://docs.rs/crate/ryft-xla-sys/0.0.3).
Ensure the dynamic loader can find them. On a machine with CUDA 13.5
and Python NVIDIA wheels, the following setup adds NVRTC 13.4 in an
isolated directory without replacing the environment's existing NVRTC.
The helper adds library paths and selects the 13.4 bindings for cudarc.
Source it in each new shell before starting Rust or Python.

```sh
source .venv/bin/activate
uv pip install --target .venv/rivet-xla --no-deps nvidia-cuda-nvrtc==13.4.92
source crates/rivet-xla/cuda-env.sh
cargo test -p rivet-xla -j 12 --features cuda-13 --tests
maturin develop -j 12 --features xla-cuda-13
python -m pytest -q tests/test_xla.py
```

```python
import rivet as rv

client = rv.XlaClient.cuda(0)
x = rv.Tensor.ones((2, 3)).cuda(0)
program = rv.make_ir(lambda x: x.sin().square(), x)
exe = client.compile_frozen(program.freeze())
y = exe.run(x)
assert y.device == x.device
```

In Rust use `XlaClient::cuda(0)?`. The index is the local CUDA ordinal.
The CUDA client also accepts CPU signatures, in which case computation
runs on the selected GPU and results return to CPU.

## Execution contract

- Compilation verifies the static signature and lowers through StableHLO.
  Unsupported operations fail at compile time. Keep the executable for reuse.
- Calls require concrete tensors matching the input shape, dtype and device.
  Trace differentiation before compilation. Python preserves single, tuple
  and list results. Rust returns flat vectors in signature order.
- Execution waits for completion and copies results into Rivet storage.
  Non-contiguous inputs are packed. CUDA transfers between Rivet and PJRT
  currently stage through host memory on both sides.
- Each platform initializes a shared client once per process. GPU allocation
  grows on demand with a BFC memory fraction of 0.75. A failed initialization
  is cached for that process. Restart after correcting plugin paths.
