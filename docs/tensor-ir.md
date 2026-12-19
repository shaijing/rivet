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
positional arguments. A callback can return one tensor or a flat list or
tuple of tensors. Repeated results preserve their identity. Both program
classes expose `inputs` and `outputs` as flat lists of specs and support
`eval(*inputs)` and `__call__(*inputs)`.

A live Python `Program` belongs to the tracing thread. Share the
`FrozenProgram` across threads. It owns the captured tensors and can
outlive the original function and Pliron context.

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
  the builder and program. Cross-frame captures and unbound abstract
  inputs are rejected.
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
Portable export also handles splits, concatenation, indexing by basic
slices, repeats and mask logic. For CPU-specific operations such as
`topk`, use `stablehlo_ir(target="cpu")` in Python or
`stablehlo_ir_with(LoweringContext { target: LoweringTarget::Cpu })` in Rust.
The exported module requires Rivet's registered CPU handlers. A missing
portable rule reports the operation name.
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
A captured native CPU mask, repeat-count vector or label vector can
also determine a result length. Tracing never downloads a device buffer
for this purpose. If inference still depends on runtime values, tracing reports
`data-dependent shape`. StableHLO export separately requires a lowering
for every operation and dtype in the program.

A concrete XLA CPU JIT call can specialize on data-dependent extents.
It evaluates the subgraph producing the size-determining operand, measures
the extent on the host and traces again on each invocation. The executable
still uses static shapes and can be reused for matching extents.
Nested traces and standalone IR export require known extents.

Pure calls with only concrete operands may run during tracing. Host
language side effects run once during the callback. Keep callbacks pure.
A manual `TransformContext.scope("ir", ...)` has no builder. The current
dialect provides no dynamic shapes, control-flow regions or native code
generation.
