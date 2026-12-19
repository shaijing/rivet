# rivet-pjrt

Run static StableHLO modules on one CPU or CUDA 13 device through
`ryft-pjrt`. The crate builds independently of Rivet tensors.
It handles PJRT initialization, device selection, signature validation,
byte transfers and asynchronous execution. Use [rivet-xla](../rivet-xla)
for Rivet Tensor conversion, tracing, JIT and compilation caches.

On CPU, `PjrtClient::import_host_buffer` borrows a dense, aligned buffer
from an `Arc<T>` where `T` implements `HostAllocation`. Both a standalone
`rivet_host::HostBuffer` and Rivet's Host storage implement this trait.
The deletion callback retains the owner while PJRT uses its memory.
Use `imported_owner::<T>()` to recover the shared owner of a live import.
`imported_host()` recovers a directly imported `rivet_host::HostBuffer`.

`PjrtBuffer::cpu_bytes` waits for readiness and pins
a dense row-major CPU buffer for read access. Use `to_bytes()` when an
owned copy or an accelerator download is required.

```rust
use rivet_pjrt::{PjrtClient, Result};

fn main() -> Result<()> {
    let client = PjrtClient::cpu()?;
    let exe = client.compile_stablehlo(r#"
      module {
        func.func @main(%x: tensor<i32>) -> tensor<i32> {
          %y = stablehlo.add %x, %x : tensor<i32>
          return %y : tensor<i32>
        }
      }
    "#)?;
    let x = client.put_bytes(&3i32.to_ne_bytes(), exe.inputs()[0].clone())?;
    let y = exe.run_buffers(&[x])?;
    let z = exe.run_buffers(&y)?;
    assert_eq!(z[0].to_bytes()?, 12i32.to_ne_bytes());
    Ok(())
}
```

The CPU client requests one logical device even when multiple cores are
available. This avoids extra worker threads from the plugin's default of
four devices on single-core hosts. The device can still use multiple cores.
Call `PjrtClient::set_cpu_async_dispatch(false)?` before the first CPU use
to opt into synchronous dispatch.

Host payloads use dense row-major layout and native byte order.
`BufferSpec` describes the dimensions and element type. Scalars have
empty dimensions. Buffers are immutable and share their allocation on clone.
Pass results directly into another executable on the same PJRT device.
`is_ready()` polls the producer and `block_until_ready()` waits for completion.
`to_bytes()` waits before copying the contents to the host. Use
`client.device().synchronize()` for a barrier across earlier device work.

`run_buffers_donating(inputs, &[0])` moves the vector into the launch and
allows PJRT to reuse the first allocation. Donated buffers must be uniquely
owned. Clone any non-donated buffers you want to keep. The module must
declare compatible aliases such as `%x: tensor<i32> {tf.aliasing_output = 0 : i32}`.
The higher-level `rivet-xla` API builds these aliases automatically.

Run CPU tests from the workspace root with
`cargo test -p rivet-pjrt -j 12 --lib --tests`. For CUDA, follow the
[plugin setup](../rivet-xla/README.md) and run

```sh
cargo test -p rivet-pjrt -j 12 --features cuda-13 --test runtime -- --include-ignored
```

Use `PjrtClient::cuda(0)?` for the first local GPU. Set
`PJRT_PLUGIN_CUDA_13_LIB` before client creation to select a plugin file.

## Typed CPU custom calls

Implement `rivet_pjrt::ffi::CpuHandler` with a unique static target name and
register it once with `client.register_cpu_handler::<MyHandler>()?` before
compilation. The [scalar example](tests/runtime.rs) uses a StableHLO
`custom_call` with API version 4 and an empty dictionary for backend config.
The trampoline handles XLA metadata queries and dispatches execution to Rust.
Check argument counts, types and dimensions before accessing buffer pointers.
Pointers are valid only during execution. Handlers can run concurrently.

For a trusted native XLA FFI function, use the unsafe
`register_cpu_callback` API. The library must remain loaded for the process
lifetime. Registration belongs to the CPU plugin and survives client drops.

## Typed CUDA custom calls

With the `cuda-13` feature, implement `rivet_pjrt::ffi::CudaHandler` and
call `client.register_cuda_handler::<MyHandler>()?` on a CUDA client before
compiling the first module. Register each name once across local ordinals.
The trampoline passes the execution frame and its CUDA stream to `execute`.
The [stream probe](tests/runtime.rs) exercises this path on a real GPU.

Enqueue all device work on that stream and keep temporary allocations
alive until their last queued use. Buffer pointers refer to device memory.
Use the unsafe `register_cuda_callback` for trusted native FFI v4 callbacks
whose library remains loaded for the lifetime of the process.
