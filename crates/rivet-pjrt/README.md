# rivet-pjrt

Run static StableHLO modules on one CPU or CUDA 13 device through
`ryft-pjrt`. The crate builds independently of Rivet tensors and CubeCL.
It handles PJRT initialization, device selection, signature validation,
byte transfers and asynchronous execution. Use [rivet-xla](../rivet-xla)
for Rivet Tensor conversion, tracing, JIT and compilation caches.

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
