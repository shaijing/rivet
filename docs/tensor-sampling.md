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
| `Tensor.randn(shape, dtype="float32")` | Standard normal draws. Box–Muller uses two uniform values per element and keeps no hidden spare sample. |
| `x.rand_like()`, `x.randn_like()` | Match the input shape, floating dtype and device. |
| `Tensor.randint(low, high, shape, dtype="int64")` | Uniform integer samples from the half-open interval. The entire interval must fit the chosen dtype. Rejection sampling avoids modulo bias. |
| `Tensor.randperm(n)` | Fisher–Yates permutation of 0 through n−1 with I64 output. On CPU, the order matches the Rivet data sampler for the same seed. |

## Device selection and replay

Python factories `rand`, `randn`, `randint` and `randperm` default to
`device="cpu"`. CUDA builds accept `device="cuda"` or an explicit index
such as `device="cuda:1"`. In Rust pass `&Device::Cuda(1)`. Like operations
and weighted sampling inherit the input device. Pass `generator=` to reuse a random stream across named calls.

```python
from rivet import Tensor

x = Tensor.rand((1024,), device="cuda", seed=42)
y = x.randn_like(seed=7)
ids = Tensor.randint(0, 100, (32,), device="cuda", seed=9)
```

Replay a saved state on the same backend. CPU uses SplitMix64 and CUDA uses
Philox4x32-10, so identical seeds produce different sequences across backends.
CUDA reserves one generator step per output for uniform, normal, integer and
weighted draws with replacement. Integer retries use a separate counter.
A permutation reserves one step per swap. Nonempty sampling without
replacement reserves one step per input weight, including zeros.

CUDA generates values directly in device memory. Permutations use a serial
Fisher–Yates loop. Weighted sampling parallelizes across rows and reads back
one validation byte per row before advancing the generator.

## A single generator for all consumers

[`rivet_core::Generator`](../crates/rivet-core/src/tensor/random.rs) owns the
SplitMix64 state. The Rust and Python APIs expose `next_u64`, `next_u32`,
`next_f32`, `next_f64`, `gen_bool`, `gen_range_usize` and `shuffle`.
Uniform floats lie in [0, 1). The integer range excludes the end. Invalid
ranges and probabilities return errors without advancing the generator.
A valid Bernoulli draw consumes a word even at probability zero or one.

```python
from rivet import Generator, Tensor

g = Generator(42)
items = list(range(10))
g.shuffle(items)
assert items == Tensor.randperm(10, seed=42).numpy().tolist()
assert 2 <= g.gen_range_usize(2, 5) < 5
```

## Worker-independent streams

[`rivet_data::RandomContext`](../crates/rivet-data/src/random/context.rs)
owns the pipeline seed and epoch. Its methods return fresh core generators.
In Python, replace `Generator.for_epoch(seed, epoch)` with
`RandomContext(seed, epoch).tensor_stream()`. In Rust, replace the former
data-layer stream type with `rivet_core::Generator` and construct a raw stream
with `Generator::new(seed)`.

| Context method | Stream identity |
| --- | --- |
| `sampler_stream()` | Seed and epoch in the sampler domain. For a single shuffle, image, text and structured pipelines use the same permutation of the same input order. |
| `tensor_stream()` | Seed and epoch in the tensor domain. |
| `stream(sample, op, occurrence=0)` | Transform domain, logical sample ID and operator identity. Rust uses `SampleKey` and `OpKey`. |

Use `fork(stream)` to derive a child from the current state and a stable
identifier without advancing the parent. Assign a child per sample to make
the results independent of worker scheduling. Sharing one mutable generator
between concurrent calls makes draw order depend on scheduling.

```python
from rivet import RandomContext, Tensor

ctx = RandomContext(42, epoch=3)
root = ctx.tensor_stream()
def sample(i):
    return Tensor.rand((4,), generator=root.fork(i))

first = sample(19)
sample(7)
assert first.all_close(sample(19), 0, 0)
assert ctx.stream(7, "RandomCrop").next_u64() == 5533641612311874201
assert ctx.with_epoch(4).tensor_stream().state != root.state
```

```rust
use rivet_core::{DType, Device, Tensor};
use rivet_data::{OpKey, RandomContext, SampleKey};

let ctx = RandomContext::new(42).with_epoch(3);
let mut rng = ctx.stream(SampleKey::from_index(7), OpKey::from_parts("RandomCrop", 0));
assert_eq!(rng.next_u64(), 5_533_641_612_311_874_201);
let x = Tensor::rand(4, DType::F32, &Device::Cpu, &mut ctx.tensor_stream())?;
assert_eq!(x.dims(), &[4]);
```

Raw seeded draws, tensor epoch seeds and keyed transform streams retain
their V1 sequences. **Generic fork results and text and structured shuffle
orders changed** when the tensor-specific fork salt was removed and
pipeline shuffles adopted the sampler domain. See the [Rust integration
tests](../crates/rivet-vision/tests/tensor_streams.rs) and [Python pipeline
comparisons](../tests/test_random.py).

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
