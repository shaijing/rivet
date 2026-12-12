# Reproducible tensor sampling

## Seeds and streams

Pass a seed to replay one operation or reuse a generator to advance a
stream. Python accepts either keyword, and obtains a seed from the operating
system when neither is supplied. Rust takes a mutable generator. These
streams are for simulations and data preparation.

```python
from rivet import Generator, Tensor

g = Generator(42)
saved = g.state
x = Tensor.randn((3, 4), generator=g)
g.set_state(saved)
assert x.all_close(x.randn_like(generator=g), 0, 0)
assert Tensor.randperm(8, seed=4).numpy().tolist() == [6, 0, 5, 1, 7, 3, 4, 2]
```

```rust
use rivet_core::{DType, Device, Generator, Tensor};

let d = &Device::Cpu;
let mut g = Generator::new(42);
let checkpoint = g.state();
let x = Tensor::randn([3, 4], DType::F32, d, &mut g)?;
g.set_state(checkpoint);
assert!(x.all_close(&x.randn_like(&mut g)?, 0., 0., false)?);
let ids = Tensor::randint(-2, 3, 16, DType::I64, d, &mut g)?;
assert_eq!(ids.dims(), &[16]);
```

| Python call | Output |
| --- | --- |
| `Tensor.rand(shape, dtype="float32")` | Uniform floating values in [0, 1). The random bit count matches each storage precision, including F16 and BF16. |
| `Tensor.randn(shape, dtype="float32")` | Standard normal draws. The Box–Muller transform consumes two words per element and keeps no hidden spare sample. |
| `x.rand_like()`, `x.randn_like()` | Match the input shape, floating dtype and device. |
| `Tensor.randint(low, high, shape, dtype="int64")` | Uniform integer samples from the half-open interval. The entire interval must fit the chosen dtype. Rejection sampling avoids modulo bias. |
| `Tensor.randperm(n)` | Fisher–Yates permutation of 0 through n−1 with I64 output and the same order as the Rivet data sampler for the same seed. |

## Worker-independent streams

`Generator.for_epoch(seed, epoch)` uses the tensor domain of Rivet's V1
random context. Calling `fork(stream)` derives a child from the current
state and a logical identifier without advancing the parent. Give each
sample its own child. For multiple independent transforms per sample, fork
again with a stable operation ID. A shared generator serializes access,
but the order of competing calls can depend on the scheduler.

```python
from rivet import Generator, Tensor

epoch = Generator.for_epoch(42, 3)
def sample(i):
    return Tensor.rand((4,), generator=epoch.fork(i))

first = sample(19)
sample(7)
assert first.all_close(sample(19), 0, 0)
```

[Cross-crate tests](../crates/rivet-vision/tests/tensor_streams.rs) check
the epoch seed, raw F32 draws and permutations against `rivet-data`.
The core crate has no dependency on the dataset stack.

## Weighted sampling

```python
from rivet import Tensor

weights = Tensor([[1., 0., 3.], [0., 2., 0.]])
assert weights.categorical(seed=17)[1].item() == 1
draws = weights.multinomial(5, replacement=True, seed=17)
assert draws.shape == (2, 5)
assert set(weights[0].multinomial(2, seed=17).numpy()) == {0, 2}
```

```rust
use rivet_core::{Device, Generator, Tensor};

let weights = Tensor::from_slice(&[0f32, 2., 0.], 3, &Device::Cpu)?;
let mut g = Generator::new(17);
assert_eq!(weights.categorical(&mut g)?.to_scalar::<i64>()?, 1);
assert_eq!(weights.multinomial(3, true, &mut g)?.to_vec::<i64>()?, [1, 1, 1]);
```

The last axis holds nonnegative finite weights. The weights need not sum
to one. To sample logits, apply [softmax](tensor-numerics.md) first.
`categorical` draws one index per row and removes the final axis.
`multinomial` returns I64 indices with the final axis replaced by the number
of draws. Zero draws yield an empty result without consuming the stream.

With replacement, each row needs a positive weight. The kernel divides by
the maximum weight before building a cumulative distribution in F64.
Without replacement, the default, a row needs at least as many positive
weights as requested samples. The kernel ranks exponential draws in log
space, excluding zero weights. If any row is invalid, the original generator
state is retained. Floating-point sampling is subject to finite precision.
