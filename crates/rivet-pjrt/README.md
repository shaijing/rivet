# rivet-pjrt

Run static StableHLO modules on one CPU or CUDA 13 device through
`ryft-pjrt`. The crate builds independently of Rivet tensors and CubeCL.
It handles PJRT initialization, device selection, signature validation,
byte transfers and synchronous execution. Use [rivet-xla](../rivet-xla)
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
`to_bytes()` copies the contents to the host.

Run CPU tests from the workspace root with
`cargo test -p rivet-pjrt -j 12 --lib --tests`. For CUDA, follow the
[plugin setup](../rivet-xla/README.md) and run

```sh
cargo test -p rivet-pjrt -j 12 --features cuda-13 --test runtime -- --include-ignored
```

Use `PjrtClient::cuda(0)?` for the first local GPU. Set
`PJRT_PLUGIN_CUDA_13_LIB` before client creation to select a plugin file.
