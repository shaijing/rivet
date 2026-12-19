# Rivet Tensor Dialect

`make_ir` runs a function once with storage-free inputs. It produces a
single-block Pliron function with static tensor shapes. Use `verify()`
to check SSA structure and re-infer result types. Use `freeze()` to get
an immutable, thread-safe interpreter plan for repeated execution.

## Python

```python
import rivet as rv

bias = rv.Tensor.ones((4,))

def forward(x, w):
    y = (x @ w + bias).gelu()
    return y, y.sum(-1, keepdim=True)

p = rv.make_ir(forward, [((2, 3), "float32"), ((3, 4), "float32")])
print(p.pliron_ir())
print(p.stablehlo_ir())
p.verify()

plan = p.freeze()
x = rv.Tensor.ones((2, 3))
w = rv.Tensor.ones((3, 4))
y, total = plan(x, w)
assert total.shape == (2, 1)
```

An input can be a tensor, its `spec()` dictionary, or a pair of shape and
dtype. A tensor supplies only metadata. A list or tuple of specs becomes
positional arguments. A callback can return a tensor or a nested tree of
tensors in lists, tuples and string-keyed dictionaries. Repeated results
preserve their identity. Both program
classes expose `inputs` and `outputs` as flat lists of specs and support
`eval(*inputs)` and `__call__(*inputs)`.

A live Python `Program` belongs to the tracing thread. Share the
`FrozenProgram` across threads. It owns the captured tensors and can
outlive the original function and Pliron context.

### Structured control flow

Use `rv.fori_loop` to pass an index tensor to a body once during tracing.
Python integer bounds select a fixed trip count, while tensor bounds allow
the iteration count to change at runtime. A loop carry must retain the same
container structure, tensor shapes, dtypes and devices. Dictionary leaves
are flattened in sorted key order.

```python
import rivet as rv

@rv.jit
def accumulate(x, steps):
    def update(i, carry):
        return {"total": carry["total"] + i, "initial": carry["initial"]}

    return rv.fori_loop(0, steps, update, {"initial": x, "total": x})

x = rv.Tensor(2, dtype="int64")
assert accumulate(x, rv.Tensor(4, dtype="int64"))["total"].item() == 8

def prefix(total, item):
    value = total + item
    return value, value

total, history = rv.scan(prefix, x, rv.Tensor([1, 2, 3], dtype="int64"))
assert total.item() == 8
assert history.numpy().tolist() == [3, 5, 8]
```

- `rv.scan(f, init, xs)` scans over the leading dimension of every tensor
  in `xs`. With `reverse=True`, outputs retain the original input ordering.
  With no `xs`, pass a static `length` and the body receives `None` as its
  item. Tracing an empty scan still infers the result from one body trace.
- `rv.while_loop(cond_fun, body_fun, init, max_steps=...)` evaluates a scalar
  U8 predicate. A still-true condition after the budget raises an error.
- `rv.cond(pred, true_fun, false_fun, *operands)` traces both branches with
  the given operands. With a scalar predicate, only the selected branch executes. Both branches
  must return matching structures and tensor signatures.

Rust exposes `cond`, `fori_loop`, `scan` and `while_loop` in `rivet_core`.
Its `LoopValue` implementations cover tensors, arrays, vectors and tuples.
Use `ScanOptions`, `LoopOptions` and `WhileOptions` for the corresponding
Python keywords. For `while_loop`, passing an `Option<usize>` in place
of `WhileOptions` sets just the step budget.

Reverse mode supports `while_loop` and dynamic `fori_loop` without
`max_steps`. The forward loop counts completed iterations on the device.
The pullback differentiates the path taken, treating predicates and the
trip count as discrete. An explicit `max_steps` remains a runtime guard.
Omitting it requires the caller to ensure the loop terminates.

| Loop | Default reverse storage | With `checkpoint=True` |
|---|---|---|
| Static scan or counted range | Tape of required leaves | Binary checkpoints |
| Dynamic loop with a bound | Tape sized to the bound | Binary checkpoints |
| Dynamic loop without a bound | Binary checkpoints | Binary checkpoints |

The checkpoint stack holds the beginnings of pending intervals. To visit
the last step of an interval, replay its left half and push the resulting
midpoint state. After processing the right half in reverse, pop back to
the saved start of the left half. Each level replays at most N body calls
for N executed iterations. This costs O(N log N) body evaluations per
pullback. The stack reserves `floor(log2(bound)) + 1` states for a known
positive bound or 63 states for the nonnegative I64 count range without
a bound. These are physical capacities per retained carry leaf, even on
a short run. Zero and one step bounds need no saved history.

For a `scan` or a
statically bounded `fori_loop`, a positive `unroll` factor groups several
steps in one loop body and handles the remaining steps separately.
A single group, including a fully unrolled scan, lowers directly into
the enclosing block. A partially unrolled loop keeps a back edge for
multiple groups. The remainder follows the loop.

JVP and Jet append one coefficient per floating carry leaf and degree.
Integer indices, masks and RNG states travel only in the primal carry.
VJP traverses completed iterations in reverse and accumulates gradients
of captured values as well as the initial carry.

The default tape saves changing inputs needed by the body pullback.
A backward dependency pass through the body keeps indices, masks and
nonlinear coefficients. It skips write-only history buffers and linear
updates whose outputs never feed a coefficient or a runtime check.
For instance, a loop that repeatedly doubles a tensor needs no carry
history. Nested conditions propagate dependencies from each branch to
its own captures. Nested loops include predicate dependencies and follow
dependencies between carry leaves until the set stops changing. Replay
also preserves the inputs required to reconstruct future live leaves.
Unknown primitives conservatively retain their operands. When no history
is needed, the pullback skips checkpoint storage and recomputation.

Under `vmap`, a shared predicate can select a single branch for the
whole batch. For independent predicates, simple elementwise branches
can evaluate both alternatives and select by lane. A batched while loop
carries an active mask and keeps the previous state in lanes that already
finished. Masking floating inputs as well as outputs prevents invalid
derivatives in inactive lanes from contaminating the pullback.
Divergent checked branches and bodies outside the vectorized subset use
a device-side scan over lanes to preserve error behavior.

```python
def grow(x, limit):
    return rv.while_loop(
        lambda t: t < limit,
        lambda t: t.square(),
        x,
        max_steps=4,
        checkpoint=True,
    )

x = rv.Tensor(2.0, dtype="float32")
limit = rv.Tensor(10.0, dtype="float32")
assert rv.grad(lambda t: grow(t, limit), x).item() == 32.0

# The same portable module can be compiled by a CPU or CUDA client.
hlo = rv.make_ir(grow, [x, limit]).stablehlo_ir()
compiled = rv.XlaClient.cpu().compile_stablehlo(hlo)
assert compiled(x, limit).item() == 16.0
```

### Inspecting nested programs

Rust exposes `Program::regions()?` and `FrozenProgram::regions()`. Python
exposes the same immediate children through `.regions`. Each
`NestedRegion` identifies its parent instruction and its role. In Rust,
`RegionPrimitive` carries the scan length or optional while bound. Python
exposes these as `primitive`, `length` and `max_steps`. The length counts
executions of the grouped body after unrolling. Remainder steps appear
in the enclosing program.

`RegionSignature` describes all block inputs and results. Carry leaves
come first, followed by captures in first-use order. For each
`RegionCapture`, `parent_slot` indexes the enclosing frozen program's
SSA values and `input` indexes the child block arguments. A child
`program` accepts these inputs explicitly and returns a flat tuple in
Python or a vector in Rust. The outer Python program retains the original
output tree.

```python
import rivet as rv

def advance(x, limit, step):
    return rv.while_loop(lambda y: y < limit, lambda y: y + step, x, max_steps=8)

x = rv.Tensor(1, dtype="int64")
ir = rv.make_ir(advance, [x, x, x])
condition, body = ir.freeze().regions
assert condition.captures[0].parent_slot == 1
assert body.captures[0].parent_slot == 2
assert body.program(x, x)[0].item() == 2
```

## Rust

```rust
use rivet_core::{DType, Device, Result, Tensor, TensorSpec, make_ir};

fn example() -> Result<()> {
    let spec = TensorSpec::new((2, 3), DType::F32, Device::Cpu);
    let program = make_ir(|xs| xs[0].sin()?.square(), &[spec])?;
    program.verify()?;
    let mlir = program.stablehlo_ir()?;
    assert!(mlir.contains("stablehlo.sine"));
    let plan = program.freeze()?;
    drop(program);

    let x = Tensor::ones((2, 3), DType::F32, &Device::Cpu)?;
    let ys = plan.eval(&[x])?;
    assert_eq!(ys[0].dims(), &[2, 3]);
    Ok(())
}
```

The Rust callback accepts a tensor slice and returns a `Result<O>` where
`O: DiffValue`. This trait flattens tensor results and imposes no
differentiability requirement. Both execution APIs return `Vec<Tensor>`.

## Dispatch and representation

- `bind` keeps concrete calls on the eager path. For a traced operand,
  `tensor::transform::dispatch` selects the owning frame. It temporarily
  hides unrelated inner frames and restores them on return or unwind.
- Each `make_ir` frame owns its builder. Inputs are block arguments.
  An IR tracer holds a frame-local value number. Pliron handles stay in
  the builder and program. Ordinary traces reject unrelated tracers and
  unbound abstract inputs. A control-flow region lifts values from its
  enclosing trace to explicit arguments after the carry leaves.
- Each `rivet.cond`, `rivet.while_loop` or `rivet.scan` operation owns two
  single-block Pliron regions. Freezing reconstructs typed child programs
  from block arguments, operations and returns. Lowering emits them into
  StableHLO regions and propagates the first failing runtime check through
  the selected branch or loop carry. The exported module is self-contained.
- An `ir(Plain "rivet.sin")` declaration in `define_ops!` generates the
  dialect operation, typed staging rule and typed replay call. Other
  parameter codecs preserve axes, shapes, reduction settings, scalar
  dtypes and exact bit patterns. The operation's `abstract_eval` produces
  its SSA result types without selecting a backend.
- `rivet.tensor` represents shape and element type. Device constraints are
  checked against the program signature. Concrete tensors used with
  traced operands are captured by identity. A `rivet.capture` slot refers
  to the program's constant pool. The printed text alone cannot restore
  captured data.
- Freezing walks Pliron operands and results, validates their types,
  numbers values, and determines when each temporary can be released.
  Each evaluation allocates a fresh environment and replays typed calls
  through `bind`. This supports outer differentiation and nested staging.
  Execution still requires a backend for the selected dtype and device.

## JIT staging

`rivet_core::trace_jit` and `rv.trace_jit` accept the same callback and
input specs as `make_ir`. They enter a `TransformKind::Jit` frame, dispatch
through the registered IR rules and return a verified `FrozenProgram`.
This works without XLA. For lazy compilation and signature caching use
[the XLA JIT API](../crates/rivet-xla/README.md#jit-and-compilation-caches).

## StableHLO export

Both `Program` and `FrozenProgram` expose `stablehlo_ir()`. Rust returns
`Result<String>` and Python returns `str`. The result is MLIR assembly
with a single `func.func @main`. Arguments and results follow the flat
signature in trace order. Device placement stays outside the module.

The exporter walks the verified frozen SSA plan and creates typed operations
in a fresh Pliron context using the [stablehlo crate](https://docs.rs/stablehlo/0.4.0/stablehlo/).
It verifies the resulting module before printing it with the crate's
`mlir-interop` feature. These steps run in Rust without an installed LLVM,
MLIR, XLA or Python runtime. Captures become dense constants in logical
row-major order, so exporting can copy device data to the host and include
model weights in the text. Pass large weights as inputs to avoid embedding
them.

Lowering covers common arithmetic and transcendental functions, views,
casts, broadcasts, matrix products, tanh GELU, softmax, log-softmax and
floating-point sum, product, mean, minimum and maximum reductions.
Portable export also handles indexed updates, stable sorting, top-k,
sequence padding, spatial sampling, quantization, linear solves and
explicit random state. LU, QR, SVD and Eigh require a CPU or CUDA
target with registered vendor handlers. A checked module adds one
physical status output. See the [status ABI](../crates/rivet-xla/README.md#runtime-checks-in-exported-graphs).
The same program remains available for interpreter replay. Floating-point
reduction order and intermediate precision can vary across backends.

The optional CPU integration test in `tests/test_stablehlo.py` uses
JAX and jaxlib 0.12.1 to parse and verify the assembly, serialize a portable
artifact, compile the assembly with OpenXLA and compare against eager
results. Run `python -m pytest tests/test_stablehlo.py` with those
packages installed to include it. Rivet does not load a PJRT plugin
or compile code during export.

For explicit native compilation and execution on CPU or CUDA 13, see the
[optional rivet-xla runtime](../crates/rivet-xla/README.md).

## Coverage and limits

Inspect `OpId::Sin.primitive().ir_kind` or `rv.Primitive("sin").ir_kind`.

- `direct` emits a dialect operation when an operand is traced. This includes
  variadic inputs (`cat`, `einsum`), optional inputs (`layer_norm`, `conv2d`)
  and variable result lists (`split`, `meshgrid`). Replay preserves tensor
  indices as SSA operands and stores basic slices as attributes.
- `capture` evaluates deterministic factories such as `ones` at trace time.
  The builder captures the result on first use.
- `composite` stages the operations produced by a metadata-only call.
  Consuming `iter_dim` emits one `narrow` per requested item.
- `unsupported` covers `contains_nan`, `all_close` and `argmax_abs`, whose
  host scalar results cannot carry a tensor tracer.
- `effectful` rejects mutable random draws and exclusive updates during
  recording, including calls without traced inputs. For pure random draws,
  pass an [explicit RNG state](../crates/rivet-xla/README.md#explicit-random-state-on-cpu)
  as a tensor input and return the updated state.

`make_ir` and `trace_jit` require statically known result shapes. For example,
`lengths_to_mask(8)` specifies its width, and `bincount(8, max_bins=8)`
fixes its bin count. An empty input fixes the result length of `nonzero`.
A captured CPU mask, repeat-count vector or label vector can
also determine a result length. Tracing never downloads a device buffer
for this purpose. If inference still depends on runtime values, tracing reports
`data-dependent shape`. StableHLO export separately requires a lowering
for every operation and dtype in the program.

A concrete CPU or CUDA JIT call can specialize on data-dependent extents.
It evaluates the subgraph producing the size-determining operand, measures
the extent on the host and traces again on each invocation. The executable
still uses static shapes and can be reused for matching extents.
Nested traces and standalone IR export require known extents.

Pure calls with only concrete operands may run during tracing. Host
language side effects run once during the callback. Keep callbacks pure.
A manual `TransformContext.scope("ir", ...)` has no builder. The current
dialect provides no dynamic shapes, control-flow regions or native code
generation.

## Image transforms in a compiled function

Pass crop origins and flip masks as tensor arguments to reuse the compiled
function across batches. Keep the window size, padding, layout and normalization
statistics fixed. For example, given NHWC byte images of shape [B,32,32,3],
I32 origins of shape [B,2] with values in 0..8 inclusive, and a U8 mask [B]:

```python
import rivet as rv

def preprocess(image, origin, mask):
    x = image.image_crop(origin, (32, 32), padding=4)
    x = x.image_flip("horizontal", mask=mask)
    x = x.image_normalize([0.5], [0.5])
    return x.image_layout("hwc", "chw")

batch = rv.vmap(preprocess)
compiled = rv.jit(batch)
groups = rv.jit(rv.vmap(batch))
```

The function sees one HWC image, a [2] origin and a scalar mask. The
compiled batch accepts [B,H,W,C], [B,2] and [B]. The nested version accepts
[G,B,H,W,C], [G,B,2] and [G,B]. For one origin per group and independent
flip flags, use `rv.vmap(rv.vmap(preprocess, in_axes=(0, None, 0)))`.
Each mapped axis is hidden inside the sample function. A change to the
batch shape may require another compilation.

The four-dimensional image methods apply the same sample operations via
`vmap` internally. They still accept NHWC or NCHW layout names. Inside
an explicit sample function use HWC or CHW.

Call `batch` inside the same traced function as the model to give XLA
the opportunity to fuse operations across that boundary. Actual fusion depends
on the backend. The existing DataLoader worker transforms continue to run on
the host.

### Reproducible random image transforms

To draw windows and flip decisions inside the compiled program, pass logical
sample IDs as I64 tensors. Keep each ID paired with its image when shuffling.

```python
context = rv.RandomContext(42, epoch=3)

def augment(image, sample_id):
    crop, flip = context.batch_states_many(
        sample_id, ["RandomCrop", "RandomHorizontalFlip"]
    )
    image, crop = image.image_random_crop(crop, (32, 32), padding=4)
    image, flip = image.image_random_horizontal_flip(flip, probability=0.5)
    return image, crop, flip

compiled = rv.jit(rv.vmap(augment))
```

Rust exposes `rivet_vision::pipeline::op::SampleContext::batch_states`
with a `RandomContext`, a tensor of IDs and an `OpKey`. The result preserves
the IDs' shape and device. Each element contains the same 64 state bits as
the corresponding Host stream. Repeated IDs replay the same decisions. Use
the zero-based `occurrence` to distinguish operators of the same kind.
For multiple keys use `SampleContext::batch_states_many` with a slice of
`OpKey` values. Python accepts names and `(name, occurrence)` pairs.
Concrete calls submit one program with scalar operands for the transform
seed and each operator key. Changing the epoch, global seed or key values
preserves the specialization when the tensor signature and key count match.

The context in the example is fixed at trace time. To reuse a compiled
function across epochs, derive the states with `context.with_epoch(epoch)`
outside the function and pass the two state tensors as runtime inputs.

Both transforms return the image and the next state. A scalar state shares
a decision across the batch. Pass a vector of length B for independent draws.
Crop sizes use [height, width] with symmetric zero padding. The sampler draws
top then left, even for a single valid window. Flip consumes one F64 draw
even at probabilities 0 and 1.

CUDA draws integer candidates for all batched streams together. For one
or two draws with at most eight rejected words in the SplitMix64 period,
a fixed set of candidates covers every possible retry. Selecting the first
accepted words on device avoids a host predicate read for each crop batch.
Larger cases use a loop. When a
candidate is rejected, each stream retains its accepted draws in order and
refills only its missing positions. The returned state counts every draw,
including rejections.

### Overlapping image uploads and execution

Use `pipeline.execute(device="cuda:0", device_prefetch=2)` in Python or
`loader.prefetch_to_device(device, 2)?` on a compiled Rust image loader.
The producer prepares and submits up to two batches ahead, including the
batch being transferred. This limit is independent of host worker prefetch.
The iterator preserves sampler order and stops after a producer error.
Dropping it disconnects the queue and joins the producer.

Consume the returned tensors directly in compiled operations. PJRT tracks
readiness. To bound device work, retain a small queue of results, wait for
the oldest result when the queue fills, then drain it before ending a timer.
Python image loaders use the Rust loader's `recommended_device_prefetch`.
Direct batch reads followed by a single fused CUDA region submit on demand
without a producer thread. GPU execution remains asynchronous. Other CUDA
plans, CPU and fused NumPy output default to two prefetched batches.
Set a positive depth to overlap production with work in the consumer.
Set `device_prefetch=0` to disable the producer. The decoded CIFAR benchmark
keeps four batches in flight for CPU and CUDA and accepts `--device-prefetch 0 --in-flight 1`
for a synchronous comparison.

### Tensor IR coverage

| Operation | Rust Tensor API | Implementation |
| --- | --- | --- |
| Dynamic window | `dynamic_slice` | New `rivet.dynamic_slice` lowers to `stablehlo.dynamic_slice` |
| Per-example window | `dynamic_slice` | Starts shaped `[..., K]` lower to `stablehlo.gather` with matching input batch dimensions |
| Axis and coordinate lookup | `gather`, `gather_nd` | Existing checked indexing operations |
| Per-example lookup | `batch_gather` | Prefix batch coordinates and reuse `gather_nd` |
| Select | `where_cond` | Existing lowering to `stablehlo.select` |
| Reverse | `flip` | Existing lowering to `stablehlo.reverse` |
| Layout | `permute` | Existing permutation lowers to `stablehlo.transpose` |

Dynamic slices take I32 or I64 starts [K] or [B,K] and K static sizes.
They clamp starts to the nearest fitting window and keep all trailing axes.
Batch gather takes indices [B,...,K] into the K axes after the batch axis.
It returns [B,...] followed by the remaining input dimensions.

Rust exposes the image functions in `rivet_vision::transforms::tensor`.
Python exposes them as Tensor methods with an `image_` prefix. Use
`layout="chw"` for channel-first images and batches. The default is HWC.

- `crop` takes [top,left] in the symmetrically zero-padded image. A batch
  accepts one shared origin or independent [B,2] origins.
- `flip` reverses the horizontal or vertical axis. The optional U8 mask can
  be scalar or one value per image.
- `normalize` preserves layout. U8 uses the direct Host affine coefficients
  including the 1/255 scale. F32 uses (x - mean) / std.
- `to_tensor` returns channel-first F32, dividing U8 by 255 and preserving F32
  values. Use `image_normalize(..., layout="chw")` after `image_to_tensor()`.
- `layout` moves the channel axis and preserves the leading batch dimension.
