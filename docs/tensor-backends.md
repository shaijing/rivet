# Tensor padding, masking and backend capabilities

## Masked values

A mask is a `uint8` tensor. Every nonzero byte selects the fill value.
The input and mask broadcast over their trailing axes to a common shape.
The result has the input's dtype and owns contiguous storage. Internally,
`mask_fill` uses `where_cond` with one broadcast scalar. The fill never
needs an input-sized temporary tensor.

```python
from rivet import Tensor

x = Tensor([[1, 2, 3]], dtype="int64")
mask = Tensor([[0], [2]], dtype="uint8")
y = x.mask_fill(mask, -1)
assert y.numpy().tolist() == [[1, 2, 3], [-1, -1, -1]]
```

```rust
use rivet_core::{OpId, DType, Device, PadMode, Tensor};

let cpu = Device::Cpu;
let x = Tensor::from_slice(&[1i64, 2, 3], (1, 3), &cpu)?;
let mask = Tensor::from_slice(&[0u8, 2], (2, 1), &cpu)?;
let y = x.mask_fill(&mask, -1i64)?;
assert_eq!(y.to_vec::<i64>()?, [1, 2, 3, -1, -1, -1]);
let mirrored = x.pad(&[(1, 2)], PadMode::Reflect)?;
assert_eq!(mirrored.to_vec::<i64>()?, [2, 1, 2, 3, 2, 1]);
let filled = x.pad_constant(&[(1, 1)], -4i64)?;
assert_eq!(filled.to_vec::<i64>()?, [-4, 1, 2, 3, -4]);
assert!(cpu.supports(OpId::Matmul, DType::F32));
let copy = y.copy_to(&cpu)?;
copy.synchronize()?;
assert!(!copy.same_storage(&y));
```

Rust requires the fill value to have the exact data dtype. Python converts
the scalar once, using integer extraction for integer tensors. Out-of-range
integers raise `OverflowError`. An incompatible mask shape or dtype raises
`ValueError`. Compatible broadcasts with a zero-length axis stay empty.

## Padding

Each pair gives the widths before and after one axis. Supply pairs in axis
order, starting with the first axis you want to pad and including every
axis after it. Omitted leading axes have zero padding. For an HWC image,
use `[(top, bottom), (left, right), (0, 0)]` to preserve the channels.

| Rust | Python | Output for the row `[1, 2, 3]` |
| --- | --- | --- |
| `x.pad(&[(1, 2)], PadMode::Zero)?` | `x.pad([(1, 2)])` | `[0, 1, 2, 3, 0, 0]` |
| `x.pad_constant(&[(1, 2)], -4i64)?` | `x.pad([(1, 2)], value=-4)` | `[-4, 1, 2, 3, -4, -4]` |
| `x.pad(&[(1, 2)], PadMode::Edge)?` | `x.pad([(1, 2)], "edge")` | `[1, 1, 2, 3, 3, 3]` |
| `x.pad(&[(1, 2)], PadMode::Reflect)?` | `x.pad([(1, 2)], "reflect")` | `[2, 1, 2, 3, 2, 1]` |

Python also exposes `pad_constant(padding, value)` and accepts `mode="zero"`
for zero padding. Only `mode="constant"` accepts an explicit value.

- An empty list or all-zero widths preserve the original storage and strides.
  More pairs than axes are invalid, even if the extra pairs are zero.
- Constant padding can populate an empty axis. Edge padding can extend a
  nonempty axis by any representable width. Reflection excludes endpoints,
  so each side must be smaller than the original axis length.
- Zero-length axes left untouched keep the result empty. A scalar accepts
  only an empty list. Shape and allocation overflow are checked.
- The single-axis helpers `pad_with_zeros(dim, left, right)` and
  `pad_with_same(dim, left, right)` remain available. The latter preserves
  its original rule that any nonzero edge padding requires a nonempty tensor.
- For a batch of variable-sized samples, use [stack_padded](tensor-parity.md).
  It writes trailing gaps while stacking in one allocation.

## Device contract

CPU is the only implemented device. The capability query checks a data dtype
on that device. Shape compatibility, index dtype, auxiliary masks and memory
limits are checked by the operation itself.

```python
from rivet import Tensor

x = Tensor.ones((2, 3), dtype="int32").transpose(0, 1)
assert "add" in Tensor.op_names()
assert "add" in x.supported_ops()
assert "matmul" in x.supported_ops("float32")
assert x.supports("pad")
assert not x.supports("matmul")
assert x.supports("matmul", dtype="float32")
assert x.to_device("cpu").same_storage(x)
y = x.copy_to("cpu")
y.synchronize()
assert y.is_contiguous() and not y.same_storage(x)
```

| Rust `OpId` | Python operation key | CPU data types |
| --- | --- | --- |
| `Copy`, `Cast` | `copy`, `cast` | All nine scalar types |
| `IndexSelect`, `Sum` | `index_select`, `sum` | All nine scalar types |
| `MaskFill`, `Pad` | `mask_fill`, `pad` | All nine scalar types |
| `Matmul`, `LogSumExp` | `matmul`, `log_sum_exp` | F16, BF16, F32, F64 |

The [operation registry](../crates/rivet-core/src/tensor/ops/registry.rs) and
[CPU registry](../crates/rivet-core/src/backend/native/registry/mod.rs) also cover
the [tensor processing operations](tensor-parity.md). Use the exact, case-sensitive registry
names in `supports`. These identify backend operations, including operations
invoked through Python operators such as `add` for `x + y`. A registered name
does not imply a Python method with that name.

In Rust, `OpId::all()` lists the registry. Each identifier round-trips
through `op.name().parse::<OpId>()`. Use `device.supported_ops(dtype)` to
iterate over the subset supported by the device.

The logical operators and `any/all`
require U8 inputs. One-hot queries check the integer label dtype. Floating
math such as `sqrt` accepts all four floating dtypes, while `outer` and
`norm_l1` support F32 and F64. Queries for `mask_select` and `where_cond`
refer to the data dtype. Their masks must still be U8.

[Ordering](tensor-ordering.md) and [indexed reads and updates](tensor-advanced.md)
support all nine numeric data types. [Random generation](tensor-sampling.md)
uses floating types for uniform and normal draws, integer types for
`randint` and I64 output for `randperm`. [Sequence lengths and dense
category labels](tensor-data.md) must be integers. For
[probability functions](tensor-numerics.md) and masked softmax, query the
floating data dtype. Bitwise operations require integers.

A known operation with an unsupported dtype returns `false` from the query.
Unknown names return `Error::UnknownOpId` in Rust parsing and
`ValueError` in Python. Python also rejects unavailable device names.
A failed operation returns its own typed error, such as
`UnsupportedMatmulDType`, `UnsupportedDTypeForOp` or `DeviceMismatch`.

## Tensor frontend and dispatch

Import logical types from `rivet_core::tensor` or the crate root. The former
top-level modules `device`, `dtype`, `layout`, `shape`, `storage` and
`strided_index` have moved under the tensor frontend.

| Responsibility | Source |
| --- | --- |
| Public operations, parameters, input checks and view construction | [tensor/ops](../crates/rivet-core/src/tensor/ops/mod.rs) |
| Operation identities and scalar contracts | [registry](../crates/rivet-core/src/tensor/ops/registry.rs) and [element](../crates/rivet-core/src/tensor/ops/element.rs) |
| Device selection and allocation | [tensor/device.rs](../crates/rivet-core/src/tensor/device.rs) |
| Shared backend contracts | [device and storage](../crates/rivet-core/src/backend/mod.rs), [kernel metadata](../crates/rivet-core/src/backend/definition.rs), [fixed-arity kernels](../crates/rivet-core/src/tensor/ops/typed.rs) and [special contracts](../crates/rivet-core/src/tensor/ops/special.rs) |
| CPU adapters | [storage and layouts](../crates/rivet-core/src/backend/native/adapter.rs), [whole operands](../crates/rivet-core/src/backend/native/kernels/linalg/matmul.rs), [factories](../crates/rivet-core/src/backend/native/kernels/creation/factory.rs), [mutations](../crates/rivet-core/src/backend/native/kernels/linalg/bindings.rs), [joins](../crates/rivet-core/src/backend/native/kernels/layout/join.rs), [indexing](../crates/rivet-core/src/backend/native/kernels/indexing/gather_scatter.rs) |
| Logical storage and device transfers | [tensor/storage](../crates/rivet-core/src/tensor/storage/mod.rs) |
| Typed methods and scalar specialization | [internal contracts](../crates/rivet-core/src/tensor/ops/internal_kernel.rs), [linear](../crates/rivet-core/src/backend/native/kernels/linalg/adapter/mod.rs) |
| Native allocation, typed views and kernels | [backend/native](../crates/rivet-core/src/backend/native/mod.rs) |

Import `BackendDevice`, `BackendStorage` and `KernelDef` from `rivet_core::backend`.
CPU types and constants such as `CpuDevice`, `CpuStorage` and `CPU_KERNELS`
are exported by `rivet_core::backend::native` and the crate root.

Use `rivet_core::tensor::ops` for operation identifiers and options. Each
operation family owns its parameters. The [spatial inference rules](../crates/rivet-core/src/tensor/ops/infer/spatial.rs)
validate ranks, channels and output dimensions before dispatch. The
[spatial backend](../crates/rivet-core/src/backend/native/kernels/spatial/adapter.rs) creates
batched NCHW views, calls the selected kernel and restores unbatched outputs.
Keep operation dispatch in the backend and outside element loops. Use
`Storage` for allocation access, materialization and transfers.

### Logical primitives

Each `define_ops!` row generates a [Primitive](../crates/rivet-core/src/tensor/ops/primitive.rs)
indexed by `OpId`. It describes the schema, inference rule, JVP, Jet and IR strategies and optional
backend kernel signature. `abstract_eval` applies the rule without
looking up device capabilities. Use `infer` to also check backend support.

```python
from rivet import Primitive, Tensor

x = Tensor.ones((2, 3))
assert Primitive("square").infer([x])["tensors"][0] == x.spec()
y = x.transpose(0, 1).square()
assert y.shape == (3, 2)
```

Named operations go through `rivet_core::bind` before
backend selection. Each `define_ops!` entry has a zero-sized marker in
`rivet_core::primitives`. Its `PrimitiveOp<I, P>` implementation accepts typed
inputs and parameters and defines the output type.

```rust
use rivet_core::{bind, primitives, Device, Tensor};

let x = Tensor::from_slice(&[1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?;
let y = bind(primitives::Mul, [&x, &x], ())?;
let z = bind(primitives::Transpose, [&y], (0, 1))?;
assert!(z.same_storage(&y));
```

For handwritten operations, keep the public method as a forwarding call to
`bind`. For built-in markers, the registry generates `PrimitiveOp::eager`
and validates all tensor operands before calling the private `Eager`
implementation. The `auto` declarations generate the named method and
implementation together. Custom primitives implement `PrimitiveOp` directly
and are responsible for their own input validation.

### Transformation scopes

`TransformContext` tracks nested calls on the current thread. Each invocation
of `scope` pushes a fresh `TransformFrame` with a unique `TraceId`, including
when consecutive frames have the same `TransformKind`. `current()` returns a
snapshot of the top frame or `None`. `depth()` counts visible frames.
A call to `jet` with a nonempty series adds one `Jet` frame. Python
reports its kind as `"jet"`. The [Taylor rules](tensor-higher-order.md#jet-tracing-and-dispatch)
use a separate static strategy exposed as `Primitive.jet_kind`.

```rust
use rivet_core::{TransformContext as Context, TransformKind};

Context::scope(TransformKind::Vmap, || {
    let outer = Context::current();
    Context::scope(TransformKind::Jvp, || {
        assert_eq!(Context::depth(), 2);
        assert_eq!(Context::with_parent(Context::current), outer);
        assert_eq!(Context::depth(), 2);
    });
});
assert_eq!(Context::current(), None);
```

`with_parent` temporarily hides one frame. It runs the callback unchanged
when the stack is empty. Both operations restore the stack on return, error,
Python exception or Rust panic unwinding. Callbacks must run synchronously.
A child thread starts with an empty stack. Returning a coroutine or future
ends the scope before that work runs.

```python
from rivet import TransformContext

frame = TransformContext.scope("jvp", TransformContext.current)
assert frame.kind == "jvp"
assert TransformContext.current() is None
```

The labels `jvp`, `vjp`, `jet`, `vmap`, `ir` and `jit` identify scopes.
Manual scopes do not differentiate, vectorize or compile a function.
Inside an `ir`, `vmap` or `jit` scope, Taylor input structure is independent of
runtime tensor values. See [JetSpec](tensor-higher-order.md#indexed-series-and-transform-composition)
for the interface between Jet and future batching or compilation passes.

### Traced tensor values

`Tensor::as_tracer` wraps a primal tensor in the current transformation
frame. The wrapper has its own tensor ID and preserves the primal's spec,
strides, offset and backing allocation. This representation requires a
primal and does not allocate a new data buffer. Use `is_tracer` and
`trace_frame` to inspect it.

Lifting the same tracer again in its own frame preserves identity. A nested
scope adds a new layer. `primal()` unwraps only the current layer and passes
through concrete tensors and tracers from active outer frames. Obtain the
primal before leaving its scope. Escaped tracers retain their metadata but
cannot be used as values in a later scope or on another thread.

```python
from rivet import Tensor, TransformContext

x = Tensor.ones((2, 3)).t()

def inspect():
    traced = x.as_tracer()
    assert traced.is_tracer
    assert traced.trace_frame == TransformContext.current()
    assert traced.same_storage(x)
    return traced.primal()

assert TransformContext.scope("jvp", inspect).strides == x.strides
```

Built-in operations reject unresolved tracers before running kernels,
drawing random numbers or writing an exclusive destination. Data reads,
NumPy and DLPack exports and ownership transfer also require concrete
tensors. Metadata inference accepts a tracer without reading its data.

### Abstract inputs without a primal

`Tensor::abstract_tracer(spec)` creates a tensor in an IR or JIT
frame using only the shape, dtype and device. Each staging scope numbers its own
inputs from zero. Pair `ir_value_id()` with the owning frame ID to distinguish
nested or repeated traces. Wrapping an abstract tensor in a different
transformation preserves `is_abstract()`. Its outer layer can unwrap to the
IR input, whose own `primal()` reports `Error::AbstractTracer`.

```python
from rivet import Primitive, Tensor, TransformContext

def inspect_input():
    x = Tensor.abstract_tracer(((8192, 8192), "float32"))
    assert x.is_abstract and x.ir_value_id == 0
    assert x.logical_bytes == 256 * 1024**2 and x.storage_bytes == 0
    return Primitive("square").abstract_eval([x])

spec = TransformContext.scope("ir", inspect_input)
```

Python accepts the same spec dictionary, shape and dtype pair, or tensor
metadata as primitive inference. A spec provides no physical strides or
alignment. Rust callers use `?` on `layout()`, `stride()`, `strided_index()`
and `storage_alignment()`. Storage length and bytes are zero, and storage
sharing and contiguity predicates are false. A manual IR or JIT scope supports
metadata inference only. Use [make_ir or trace_jit](tensor-ir.md) to install a Pliron
builder for the lifetime of the callback. Data export rejects abstract inputs.

### Automatic differentiation

See [higher-order derivatives](tensor-higher-order.md) for Jacobians, Hessians, Taylor series and the primitive review.

Use `jvp` to evaluate a function and its directional derivative once.
`linearize` returns the primal output and a reusable linear map at the
given inputs. Its transpose maps output cotangents back to input
cotangents. `vjp` constructs that transpose directly. Neither callable
reruns the function or builds a dense Jacobian.

```rust
use rivet_core::{Device, Result, Tensor, linearize, grad};

fn example() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], 2, &Device::Cpu)?;
    let loss = |a: &Tensor| a.square()?.sum_all();
    let (y, push) = linearize(loss, &x)?;
    let pull = push.transpose();
    assert_eq!(push.call(&x)?.to_vec::<f64>()?, [26.]);
    assert_eq!(pull.call(&y.ones_like()?)?.to_vec::<f64>()?, [4., 6.]);
    assert_eq!(grad(loss, &x)?.to_vec::<f64>()?, [4., 6.]);
    Ok(())
}
```

Rust closures accept a reference to one `DiffValue`. Implementations
include `Tensor`, `[Tensor; N]`, `Vec<Tensor>` and tuples of two or three tensors.
Python accepts one tensor or a flat tuple or list, passing each input
as a separate positional argument. Match the exact input structure for
directions and the exact output structure for cotangents. Differentiated
inputs must be floating-point tensors. Close over integer indices and masks.
Each seed must match its corresponding primal in shape, dtype and device.
Integer results such as sort indices carry a zero tangent of the same dtype.
Their cotangents are ignored. Scalar losses must be floating point.

```python
import rivet as rv

x = rv.Tensor([2., 3.])
b = rv.Tensor([1., 1.])
def loss(a, bias):
    return (a.square() + bias).sum()

y, dy = rv.jvp(loss, (x, b), (b, b))
y, pull = rv.vjp(loss, (x, b))
gx, gb = pull(y.ones_like())
y, (gx, gb) = rv.value_and_grad(loss, (x, b))
_, hv = rv.jvp(lambda t: rv.grad(lambda a: a.square().sum(), t), x, b)
```

`grad` and `value_and_grad` require a single rank-zero result and seed
its pullback with one. A constant result gives zero derivatives.
Repeated uses of an input contribute additively. Inputs captured by a
closure are constants for that invocation and can still carry derivatives
in an enclosing transform.

Built-in primitives declare a typed rule strategy with `jvp(...)` in
`define_ops!`. Concrete inputs take the eager path. When a primitive sees
an active differentiation tracer, its rule unwraps one frame and calls
`bind` on the primals under the parent frame. Composite rules delegate to
differentiable tensor operations. Direct JVP evaluates tangent operations
immediately. Linearization records those same operations with symbolic
inputs and saves the coefficients needed for reuse. The pullback walks
the retained instructions backwards, transposing each linear operation.
For example, broadcasting transposes to summation over expanded axes.

Inspect the strategy with `OpId::Matmul.primitive().jvp_kind` in Rust or
`rv.Primitive("matmul").jvp_kind` in Python. Every built-in declaration
requires one strategy. New primitives must also implement the matching
typed rule for their operands, parameters and output.

| Rust strategy | Python value | Behavior |
| --- | --- | --- |
| `Linear` | `linear` | Apply the linear part to the input directions. |
| `Bilinear` | `bilinear` | Vary each factor separately and sum the contributions. |
| `Composite` | `composite` | Differentiate the underlying tensor operations. |
| `Custom` | `custom` | Apply a specialized rule, including multi-output rules. |
| `Zero` | `zero` | Compute the primal with a zero tangent, including comparisons and random samples. |
| `Independent` | `independent` | Construct a result without tensor operands. |
| `NonDifferentiable` | `non_differentiable` | Reject an exclusive update with traced operands before writing. |

For example, sorting gathers directions using the permutation of the
primal values. A pullback scatters them back, adding contributions at
repeated indices. Min and max reductions split ties evenly. Operations
that return indices follow the selected index. Random draws take place
during primal evaluation and are never replayed by a linear map.

Derivatives are local. QR assumes a nonsingular leading square block of
the reduced R factor. Eigenvector and singular-vector derivatives require
distinct eigenvalues or singular values. The reduced SVD also assumes
full rank. Degenerate inputs can yield non-finite values or a solver error.

Some specialized linear actions, including convolutions and spectral
transforms, use a general transpose that contracts one basis direction at
a time with the cotangent. It avoids a dense Jacobian but can require one
kernel evaluation per input element. Prefer small inputs for these
pullbacks. The selected backend must support both primal and derivative
operations. Keep callbacks synchronous and avoid side effects.

### Registering an operation

Each family declares its operations with `define_ops!` beside the Rust
methods. The [definition](../crates/rivet-core/src/tensor/ops/definition.rs)
records the public key, family, primary Rust method, schema and inference rule.
The method supplies the key by default. For example, the `cast` key
explicitly points to `Tensor::to_dtype`.

Assign the operation a unique numeric slot in its family's `define_ops!`
declaration. Register new families in [registry.rs](../crates/rivet-core/src/tensor/ops/registry.rs).
Slots determine the order of `OpId::all()`, `PRIMITIVES` and Python queries.
The compiler checks for missing definitions, unused registrations and
duplicate keys. Register CPU support separately in the owning backend module.
For example, the native spatial module includes `Conv2d` in the `FLOATS`
group of its `cpu_kernels!` declaration.

Use `OpId::Matmul.primitive()` to inspect a single entry or iterate over
`rivet_core::PRIMITIVES`. Python exposes the same metadata through
`Tensor.op_definitions()` as ordered triples of key, family and Rust method.
After rebuilding the Python extension, run `just tensor-op-stub` in the
active virtual environment to update the Python literal type. The backend
tests check the generated names and their order.

### Inspecting a registered signature

Every registration supplies a typed family, execution kind and schema.
For example, the spatial family declares the optional bias in the operand
count and keeps convolution options separate.

```rust,ignore
198: Conv2d => Tensor::conv2d, Kernel, Range(2, 3) -> Tensor [options] => spatial_op, Structured jvp(Custom);
```

Use `OpId::Conv2d.primitive().family.name()` for the family string.
The Rust `family` field now holds an `OpFamily` enum. The six `OpKind`
variants distinguish kernel operations, shared-storage views, composites,
factories, exclusive mutations and transfers. These labels describe the
primary Rust entry point.

`OpSchema::inputs` counts tensor operands, including the receiver and
supplied optional tensors. List operands count individually. A missing
upper bound means the list is variadic. The output describes the successful
Rust return value, including lists, iterators, booleans, indices and unit.
Parameters list the other argument names in signature order. Input count
checks leave shape, dtype and parameter value checks to the operation.

```python
schema = Tensor.op_schema("conv2d")
assert schema["parameters"] == ["options"]
assert Tensor.op_accepts_inputs("conv2d", 2)
assert Tensor.op_accepts_inputs("conv2d", 3)
assert Tensor.op_schema("cat")["max_inputs"] is None
```

Use `Device::op_info(id)` or `Device::op_registry(Some(dtype))` to look up
the definition, optional kernel and supported dtypes together. With `None`,
the iterator includes every definition in registration order. The Python
queries require no tensor allocation and default to CPU.

```python
entry = Tensor.op_info("transpose")
assert entry["kind"] == "view" and not entry["has_kernel"]
assert Tensor.op_info("scale")["kind"] == "in_place"
```

`has_kernel` reports a backend registration. `uses_kernel_dispatch` reports
whether the declaration has a kernel signature. Views and composites use
`NoKernel`. Their implementations may call other operations.

### Calling an operation

Use named methods in Rust and Python. Rust also exposes `bind` with a
concrete marker from `rivet_core::primitives`. The marker determines the
input, parameter and result types at compile time. Runtime names support
metadata lookup and inference only.

```python
from rivet import Tensor

x = Tensor.ones((2, 3))
y = x.add(x)
values, indices = y.topk_with_indices(k=2, dim=-1)
```

These declarations select static kernel contracts.

```rust,ignore
210: Add => Tensor::add, Kernel, Fixed(2) -> Tensor [] => strict, Typed(Point), auto jvp(Linear);
28: Sum => Tensor::sum, Kernel, Fixed(1) -> Tensor [dim] => reduce, Typed(Reduction), auto jvp(Linear);
70: Cumsum => Tensor::cumsum, Kernel, Fixed(1) -> Tensor [dim] => order, Typed(Axis) jvp(Linear);
```

Every direct implementation uses `Kernel<Op>::run`. The operation's
`KernelSpec` defines the borrowed argument tuple and return type. Random
operations include a mutable generator and mutations borrow exclusive
destinations. Internal primitives use the same contract for validated
iterators, predicates and writers without adding public operation IDs.

The [shared dispatch module](../crates/rivet-core/src/backend/dispatch.rs)
selects the device at runtime. Each branch calls a statically bound
`Kernel<Op>`. For public direct operations, `SupportedDTypes<Op>::DTYPES`
describes the backend's dtype support. The CUDA registry generates both
these lists and the metadata used by capability queries. Missing CUDA
kernels get typed implementations that return `UnsupportedBackendOperation`
and stay out of the capability table. Special operations and internal
primitives pass borrowed arguments through `Dispatch` unchanged.

For these declarations, `define_ops!` generates a marker implementing
`TensorOp`. Its associated types specify inputs, parameters, plan and output.
`execute::<Op>()` selects the device, validates inputs and computes the plan.
An identity rule can return the original storage, for example for a scalar
cumulative sum. Otherwise the device runs its `Kernel<Op>` implementation.
Reduction execution and metadata inference share a plan that resolves
signed axes, output shape, keepdim and correction.

Backend kernels that delegate to a typed eager implementation use
`Forward`. The operation is fixed by the kernel type. For example,
`MaskSelect: Structured(Forward)` passes the input and mask directly to
`primitives::MaskSelect.eager` without entering the transform stack twice.

### Views and random factories

Views share storage with their source. `iter_dim` yields views lazily.
Pass a mutable generator to Rust random methods. In Python, use the
`generator` keyword to draw from a caller-owned stream.

```python
from rivet import Generator, Tensor

rng = Generator(7)
x = Tensor.rand((2, 3), generator=rng)
columns = x.iter_dim(-1)
assert next(columns).same_storage(x)
indices = Tensor([2, 0], dtype="int64")
selected = x[:, indices]
assert selected.shape == (2, 2)
```

### Exclusive updates

The registry identifies mutations with `OpKind::InPlace`. Rust callers can transfer a unique tensor with
`try_into_exclusive()` or create a private contiguous copy with
`ExclusiveTensor::copy_from_tensor`. Both types expose borrowed metadata
through `spec()` and `layout()`. Transferring ownership preserves the shape,
strides and element offset. Rust's `ExclusiveTensor::into_parts()` returns
`(Storage, StridedLayout, TensorSpec)` and consumes the handle.

The destination counts as the first operand in the schema. Named updates
such as `axpy` borrow immutable tensors. `rotate` and `swap` require a
distinct exclusive peer. Rust checks the access mode at compile time.
Python checks the operand types and borrowing rules before mutation.

Python's `ExclusiveTensor(source)` copies logical elements once so the
source and its existing views stay immutable. Its `spec()`, `strides`,
`storage_offset` and `storage_bounds()` describe the contiguous copy.
Calling `into_tensor()` consumes the exclusive handle and transfers the
updated allocation to an immutable tensor without another copy.

```python
from rivet import ExclusiveTensor, Tensor

x = Tensor.ones((2, 3))
dest = ExclusiveTensor(x)
dest.scale(alpha=2.0)
dest.axpy(x, alpha=3.0)
result = dest.into_tensor()
assert result.numpy().tolist() == [[5.0] * 3] * 2
```

### Structured operations

`Typed(Structured)` matrix kernels receive fixed-size operand arrays and
a concrete output shape. Each input retains its own shape and strides.
Other structured operations use `Kernel<Op>` with `OpParams` and an
inferred output specification. The frontend checks the typed result against
that specification, including each component of multi-output results.

The `Join` marker uses the same borrowed shape plan for metadata inference
and execution of `cat` and `stack`. A stack axis refers to the output rank.
At axis zero the CPU kernel appends each logical input directly to the
aligned output buffer. Other axes use a list of typed views to interleave
the inputs.

Python exposes matrix operations in `rivet.linalg` and mutable updates on
`ExclusiveTensor`. Convolution and STFT accept optional tensor operands
directly.

```python
from rivet import Tensor, linalg

a = Tensor.ones((2, 3))
b = Tensor.ones((3, 4))
seed = Tensor.ones((2, 4))
out = linalg.addmm(seed, a, b, alpha=2.0, beta=0.5)

image = Tensor.ones((8, 8, 3))
weight = Tensor.ones((4, 3, 3, 3))
bias = Tensor.ones((4,))
conv = image.conv2d(weight, bias, layout="hwc", padding=1)
frames = Tensor.ones((32,)).stft(8, hop_length=4, window=Tensor.ones((8,)), norm="ortho")
```

### Inferring shape and dtype

Every entry in `PRIMITIVES` supplies a Rust inference function. The registry
checks tensor arity, device, dtype support and shape overflow. The selected
rule resolves the output metadata without reading or allocating tensor data.
[`rivet_core::tensor::TensorSpec`](../crates/rivet-core/src/tensor/spec.rs)
describes shape, dtype and device independently of storage and strides.
Use `tensor.spec()` for an existing input, or describe a hypothetical input
with `TensorSpec::new`.

```rust
use rivet_core::{DType, Device, InferOptions, OpId, TensorSpec};

let a = TensorSpec::new((2, 3), DType::F32, Device::Cpu);
let b = TensorSpec::new((3, 4), DType::F32, Device::Cpu);
let out = OpId::Matmul.infer(&[a, b], &InferOptions::default())?;
assert_eq!(out.tensors[0].shape, [Some(2), Some(4)]);
# Ok::<(), rivet_core::Error>(())
```

Python accepts tensors, dictionaries returned by `spec()` and
`(shape, dtype)` pairs. Use the registered key corresponding to the intended
Rust operation, including distinct keys for strict and broadcasting operations.

```python
from rivet import Tensor

x = ((2, 3), "float32")
out = Tensor.infer("topk_with_indices", [x], dim=-1, k=2)
assert out["tensors"][1] == {"shape": (2, 2), "dtype": "int64", "device": "cpu"}
assert Tensor.infer("argwhere", [x])["tensors"][0]["shape"] == (None, 2)
```

`OutputSpec.output` identifies the return form. Tensor results appear in
return order. A data-dependent extent is `None`. Known empty dimensions
remain zero. Rust uses `TensorSpec<Shape>` by default and defines
`InferredTensor` as `TensorSpec<Vec<Option<usize>>>`.
Rust callers can use `InferredTensor::concrete()` to obtain a
`TensorSpec` when every extent is known. Iterators describe one item and
`iterator_len`. Scalar booleans, indices and unit results have no tensor entries.

For shared and exclusive operations, `Tensor.infer` accepts keywords from
the operation schema. The parser projects them onto the Rust inference
options. Inference never advances a generator.

```python
args = {"dim1": 0, "dim2": 1}
assert Tensor.infer("transpose", [x], **args)["tensors"][0]["shape"] == (3, 2)
```

For metadata-only calls, use the fields of
[InferOptions](../crates/rivet-core/src/tensor/ops/spec.rs) directly.
For example, `full` can infer from `shape` and `dtype` without a fill value.
Common mappings include the following.

| Option | Meaning |
| --- | --- |
| `dim`, `dims` | Signed axis or axis list. Use two axes for transpose, diagonal, trace and flatten. Quantization uses `dim` for its optional channel axis. |
| `shape`, `dtype` | Target or factory shape and dtype, normalized shape, or padded sample shape. Use `reshape_infer` or `view_infer` for a single inferred axis. |
| `keepdim`, `correction` | Reduction parameters where the registered method accepts them. Fixed keepdim variants always retain selected axes. |
| `n`, `k` | Count for classes, samples, histogram bins, steps, contraction axes or FFT length. Top-k uses `k`. |
| `range` | Integer start, exclusive end and step. Floating ranges use repeated addition and have unknown length unless supplied via `n`. |
| `size`, `start`, `step` | Size vector for splits, repeats, resizing or windows. Python also accepts one integer. Use `start` for get or narrow and `step` for unfold, fold or STFT hop length. |
| `source`, `destination` | Axis lists for movedim or left and right contraction axes. Einsum uses `equation`. |
| `indices`, `array_positions` | Basic slice components and positions of extra tensor operands within an advanced index. |
| `padding`, `kernel`, `stride`, `dilation`, `output_padding`, `groups` | Spatial vectors in axis order. Padding uses pairs with equal sides for convolution and pooling. Set `channels_last` for channel-last layouts. |

Successful inference describes output metadata. Execution still validates
storage strides, aliasing, parameter values and tensor contents such as
index bounds. A view can therefore have an inferable shape and still
require a contiguous copy or fail its layout check.

### Scalar and storage traits

Use `T: WithDType` for the scalar-to-dtype mapping. Generic functions that
construct or read tensors now require `T: TensorElement`. Move direct CPU
storage conversions to `rivet_core::backend::native::CpuElement`.
The built-in scalar types implement all three traits.

```rust
use rivet_core::tensor::{Device, Tensor, TensorElement};

fn first_pair<T: TensorElement>(values: [T; 2]) -> rivet_core::Result<Tensor> {
    Tensor::from_slice(&values, [2], &Device::Cpu)
}
```

### Layout bounds

`Tensor::spec()` borrows the tensor's logical shape, dtype and device.
Use `tensor.spec().clone()` if an owned specification is needed.
For a backed value, `Tensor::layout()?` returns a copyable `LayoutRef` that borrows that same shape
and the tensor's `StridedLayout` (element strides and start offset).
The tensor node stores its identity and `TensorSpec` separately from
`TensorRepr`. The `Concrete` variant pairs shared storage
(`Arc<Storage>`) with a physical layout. An `ExclusiveTensor` always
owns its storage directly through `ConcreteTensor<Storage>`.
View transformations return an owned `Layout`. Call `layout.as_ref()` to
pass it to a kernel or `tensor.layout()?.to_owned()` to retain a layout
independently of the tensor.

Rust callers can check `tensor.layout()?.validate_for_storage(storage_len)`. Python
exposes the same check on a tensor. Pass the length of the backing storage
in elements. Offsets and strides count toward the required length.
Empty views never address storage.

```python
from rivet import Tensor

view = Tensor.ones((3, 4), dtype="float64")[1:, 1:3]
assert view.storage_offset == 5
assert view.storage_bounds() == (5, 10)
view.validate_for_storage(11)  # The last element is at offset 10.
```

## Native CPU backend

Import the CPU device and storage types from `rivet_core::backend`.
The [native backend](../crates/rivet-core/src/backend/native/mod.rs)
exports the element traits directly, for example
`rivet_core::backend::native::BinaryElement`. Its
[device](../crates/rivet-core/src/backend/native/device.rs) handles
allocation and capability queries. Its
[storage](../crates/rivet-core/src/backend/native/storage/mod.rs) implements
layout-aware copying and casting. The
[kernels](../crates/rivet-core/src/backend/native/kernels/mod.rs)
are internal to the crate.

### Kernel registrations and capabilities

The native backend separates storage, binding and computation.

- [Storage](../crates/rivet-core/src/backend/native/storage/mod.rs) owns aligned
  allocation, typed access and logical copies.
- [Adapters](../crates/rivet-core/src/backend/native/adapter.rs) borrow tensor
  inputs and validate finished outputs.
- [Bindings](../crates/rivet-core/src/backend/native/bindings.rs) generate
  `Kernel<Op>` implementations and metadata from `cpu_kernels!`.
- [Kernel families](../crates/rivet-core/src/backend/native/kernels/mod.rs)
  group implementations by operation. Add a new registration table to
  `FAMILIES` here. A helper used only by one family stays in its directory.

The [CPU registry](../crates/rivet-core/src/backend/native/registry/mod.rs)
assembles the backend modules' declarations into `CPU_KERNELS` at compile
time. Each `KernelDef` records the operation ID and supported primary data
types. Its slot is indexed by the same `OpId` as `PRIMITIVES`. This includes
factories, transfers, exclusive operations and operations currently implemented
by typed tensor methods over CPU storage. The same declarations generate trait
implementations. `Device::kernel` exposes capability metadata.

```rust,ignore
Add: Point(|[(x, l), (y, r)]| pair!(x, l, y, r, Arithmetic::add)),
Cumsum: Axis(|[(x, l)], axis| x.scan(l, axis, Scan::Sum)),
Matmul: TypedStructured(|[x, y], shape| matmul(x, y, shape)),
```

The compiler checks each implementation against the frontend contract.
Point kernels receive storage and layout pairs. Axis kernels also receive
a normalized axis. Reduction kernels use a validated plan to select a
single-axis, global or grouped implementation. Factory and exclusive
contracts carry generator state and mutable destinations where required.
Python exposes `kernel_signature` and `function_bound` through
`Tensor.op_info()` and `Tensor.op_registry()`.

Views and composites have empty kernel slots. CPU views support all storage
types. Each family declares its composite dtype contracts alongside its
kernels, for example `Mv: Composite` in the `FLOATS` group. The registry
checks coverage at compile time and indexes dtype support by `OpId`.

Rust callers constructing kernel metadata must pass the actual signature
to `KernelDef::new(id, dtypes, signature)`. The former `Typed` placeholder
has been removed. Python reports `None` for views and composites.
Use `supports` or `supported_dtypes` to check whether an operation is available.
Use `kernel` and `kernels` to inspect direct registrations.

```rust
use rivet_core::{CPU_KERNELS, DType, Device, OpId};

let cpu = Device::Cpu;
let kernel = cpu.kernel(OpId::Matmul).expect("registered CPU matrix product");
assert_eq!(Some(kernel), CPU_KERNELS[OpId::Matmul as usize].as_ref());
assert!(kernel.supports(DType::F32));
assert!(cpu.kernel(OpId::Transpose).is_none());
assert!(cpu.supported_dtypes(OpId::Transpose).contains(&DType::I64));
```

```python
from rivet import Tensor

x = Tensor.ones((1,))
kernels = dict(x.kernel_definitions())
assert "transpose" not in kernels
assert "int64" in x.supported_dtypes("transpose")
assert x.supported_dtypes("broadcast_matmul") == kernels["matmul"]
```

When adding a new kernel family, include its declaration in
[`kernels::FAMILIES`](../crates/rivet-core/src/backend/native/kernels/mod.rs).
Compilation checks that every direct CPU registration appears exactly once
and every composite has a dtype rule. Views need no CPU registration.

## Adding a backend

1. Implement allocation, capability queries and synchronization on
   [BackendDevice](../crates/rivet-core/src/backend/mod.rs). Implement `kernel` for direct
   registrations and `supported_dtypes` to include views and composites.
   Keep bindings and implementations in the backend’s own directory.
   Implement `Kernel<Op>` for each supported operation and internal kernel.
   Implement `SupportedDTypes<Op>` for direct public operations and add
   the device to the enabled backend list in
   [dispatch.rs](../crates/rivet-core/src/backend/dispatch.rs).
   The default kernel lookup returns `None`. Synchronization must surface deferred errors.
   CPU completes work synchronously.
2. Implement [BackendStorage](../crates/rivet-core/src/backend/mod.rs) for
   the concrete allocation. `try_clone` preserves the entire allocation for
   `Tensor::copy`. A successful `copy_to` copies only the logical view in
   row-major order, with independent destination storage. Explicitly
   unsupported copy and synchronization hooks return
   `UnsupportedBackendOperation`.
3. Add explicit variants and dispatch in [Device](../crates/rivet-core/src/tensor/device.rs)
   and [Storage](../crates/rivet-core/src/tensor/storage/mod.rs). Each source and target
   combination needs a transport or an explicit unsupported-operation error.
   Same-device `to_device` retains the handle. Cross-device `to_device` and
   every `copy_to` use the transfer path. Keep CPU dispatch statically typed.
4. Register the device in the [conformance suite](../crates/rivet-core/tests/backend_conformance.rs).
   It checks views, copy ownership, casts, indexing, reductions, products,
   capabilities, special floating-point values and empty reductions.
   [Python tests](../tests/test_tensor_backend.py) compare the bindings with
   NumPy, including offset, broadcast and overlapping inputs.

## Batch copies and execution

`Tensor::copy_many_to(&tensors, &Device::Cpu)` and
`Tensor.copy_many_to(tensors, device="cpu")` copy logical values in order.
Every result owns an independent contiguous allocation, including repeated
inputs. Python releases the GIL once for the batch. CPU copies complete
before return. Empty batches produce an empty list.

The CPU is the only device. A future device needs a concrete
`BackendDevice` and `BackendStorage` pair, transfer implementations for
both endpoints and tests for noncontiguous inputs and lifetime management.
Asynchronous reads would need an owner that keeps source and destination
storage alive through completion and reports deferred errors. Streams would
also need ordering, synchronization and interoperability rules for DLPack.
Current capability queries only advertise implemented operations. A
successful dtype check still requires valid shapes and options. For example,
integer interpolation supports nearest sampling, while linear sampling
requires floating data.
