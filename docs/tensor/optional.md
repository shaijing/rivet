# Masks, quantized caches and tensor files

## Boolean inputs

Rivet uses one byte per mask element. Comparisons return U8. Use
`x.to_mask()` to map zero to 0 and everything else, including NaN, to 1.
NumPy boolean arrays, NPY booleans and SafeTensors BOOL values follow the
same rule on import. A U8 array keeps its original byte values. Both NumPy
and DLPack exports advertise unsigned 8-bit integers. Use
`mask.numpy().astype(bool)` for NumPy boolean indexing.

Burn distinguishes a boolean tensor from an integer tensor in the type
system. A distinct Rivet Bool would need its own storage validation, casting,
arithmetic promotion and export rules. It would also change the dtype of
existing comparisons. Keeping U8 preserves current mask consumers and
avoids reinterpreting arbitrary bytes as Rust booleans. Mixed numeric
arithmetic still requires the operator's existing dtype checks. Cast a
mask explicitly when combining it with floating data.

## Caching features with U8 codes

A decoded feature cache can trade precision for space. Store codes, scale,
zero point and the chosen axis together in your dataset schema. Codes
have no implicit quantization metadata. Decode before floating-point math.
The three tensors can be ordinary named entries in an NPZ or SafeTensors
archive. For small groups the per-channel parameters can outweigh savings.

`quantize` accepts finite floating inputs. For each element, divide by its
positive finite scale, round ties to even, add an integer zero point in
[0, 255], then saturate to U8. `dequantize` computes
`(code - zero_point) * scale` in F64 and casts to the requested floating
dtype. Python defaults to float32 and a zero point of 0. Without an axis,
parameters are rank-zero tensors. An axis, including a negative index,
selects a vector of scales of that axis's length. Zero points can be a
matching vector or a shared scalar. Python also accepts scalar numbers.

`quantize_dynamic` returns U8 codes, F64 scales and U8 zero points. It
includes zero in each channel's range and uses its width divided by 255,
with a minimum of the smallest positive F64. The zero point is the nearest
even integer to the negated minimum divided by the scale. Empty or all-zero
groups use scale 1 and zero point 0.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from rivet import Tensor

x = Tensor([[0., 0.], [255., 510.]], dtype="float32")
q, s, z = x.quantize_dynamic(axis=-1)
with TemporaryDirectory() as folder:
    path = Path(folder) / "features.npz"
    Tensor.write_npz(path, {"q": q, "s": s, "z": z}, compressed=True)
    batch = Tensor.read_npz(path)
restored = batch["q"].dequantize(batch["s"], batch["z"], axis=-1)
np.testing.assert_array_equal(restored.numpy(), x.numpy())
```

```rust
use rivet_core::{DType, Device, Tensor};

let x = Tensor::from_slice(&[0f32, 0., 255., 510.], (2, 2), &Device::Cpu)?;
let (q, s, z) = x.quantize_dynamic(Some(-1))?;
let restored = q.dequantize(&s, &z, Some(-1), DType::F32)?;
assert_eq!(restored.to_vec::<f32>()?, x.to_vec::<f32>()?);
```

## File interchange

Enable the Rust feature `rivet-core/tensor-io`. The Python extension
enables it at build time. All readers produce owned CPU storage. Archives
use `BTreeMap<String, Tensor>` in Rust and dictionaries in Python.

| API | Format and limits |
| --- | --- |
| `x.write_npy(path)`, `Tensor.read_npy(path)` | Single numeric tensor. Read NPY v1–3 flat headers up to 1 MiB, either byte order and C or Fortran order. Object arrays, pickle and structured records are rejected. |
| `Tensor.write_npz(path, tensors, compressed=True)`, `Tensor.read_npz(path)` | Named NPY arrays using stored (default) or deflate compression. Write simple names without path separators. |
| `Tensor.write_safetensors(path, tensors)`, `Tensor.read_safetensors(path)` | All Rivet dtypes including BF16. Reserve the name `__metadata__` for the format. Only tensor entries are returned. |

Writers serialize logical elements in little-endian C order, including
strided slices and broadcast views. Use SafeTensors for BF16 because NPY
lacks a portable numeric descriptor for it. F16 works in all three formats.
A Fortran-order NPY can return a strided tensor. Use `contiguous()` when needed.

Rust `Tensor::from_npy_bytes` and `Tensor::from_safetensors_bytes` accept
borrowed byte slices, including caller-managed read-only mappings. Python
accepts bytes and can also use `Tensor.from_numpy(np.load(path, mmap_mode="r"))`
for native-endian NPY. The snapshot remains valid after closing a mapping.
Zero-copy mapped storage would require retaining the mapping owner, handling
alignment and concurrent file changes, and restricting mutable exports.
Size memory budgets for the decoded tensors and input buffer. NPZ reads
decompress each member in memory. Use trusted archives with known sizes.
