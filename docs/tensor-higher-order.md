# Higher-order tensor derivatives

For scalar losses, nest `grad` to take successive derivatives. For a vector
input, differentiate the gradient with `jvp` to get a Hessian-vector product.
Keep intermediate values as tensors until the outermost transform returns.

## Dense derivatives

```python
import rivet as rv

x = rv.Tensor([2., 3.], dtype="float64")
f = lambda t: t.square()
loss = lambda t: f(t).sum()

forward = rv.jacfwd(f, x)        # [[4, 0], [0, 6]]
reverse = rv.jacrev(f, x)        # same matrix
h = rv.hessian(loss, x)          # [[2, 0], [0, 2]]
_, hv = rv.jvp(lambda t: rv.grad(loss, t), x, x.ones_like())
```

Each transform calls the function once. `jacfwd` pushes one basis direction
per scalar input through the saved linear program. `jacrev` pulls one basis
cotangent per scalar output through its transpose. Choose the smaller basis
when possible. A forward block uses the output dtype and device. A reverse
block uses the input dtype and device. Inputs and outputs must be floating
point. Avoid forming a dense matrix when a product suffices.

For outputs `y` and inputs `x`, Jacobian block `[i][j]` has shape
`y[i].shape + x[j].shape`. The Hessian uses forward over reverse mode.
Its block `[i][j][k]` has shape `y[i].shape + x[j].shape + x[k].shape`.
A single tensor omits its collection level. Scalar axes contribute no
dimensions. A vector-valued function has one Hessian per output component.

```rust
use rivet_core::{Device, Result, Tensor, hessian, jacfwd, jacrev, jet};

fn example() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let y = Tensor::full(3f64, (), &Device::Cpu)?;
    let pair = (x.clone(), y);
    let product = |(a, b): &(Tensor, Tensor)| a.mul(b);
    let (dx, dy) = jacfwd(product, &pair)?;
    let (rx, ry) = jacrev(product, &pair)?;
    let ((xx, xy), (yx, yy)) = hessian(product, &pair)?;
    assert_eq!(xy.to_scalar::<f64>()?, 1.);
    let (_, terms) = jet(Tensor::square, &x, &[x.ones_like()?, x.zeros_like()?])?;
    assert_eq!(terms[1].to_scalar::<f64>()?, 2.);
    Ok(())
}
```

## Taylor mode

`jet` propagates a single parameterized curve through a function once. By
default term k is the k-th derivative at zero. Use `factorial_scaled=False`
in Python or `jet_with_options(f, &x, &terms, false)` in Rust for ordinary
polynomial coefficients, with the k-th derivative divided by k factorial.

```python
x = rv.Tensor(2., dtype="float64")
one = x.ones_like()
y, terms = rv.jet(lambda t: t.powf(3.), x, [one, None, None])
# y = 8, derivatives = [12, 12, 6]

_, terms = rv.jet(lambda a, b: a * b, (x, x), ([one, None], [one, None]))
# (2 + t)² has first derivative 4 and second derivative 2
```

Python takes one list or tuple of terms per input and returns one list per
output. Rust takes a slice of input structures ordered by degree and returns
a vector of output structures ordered by degree. Every input has the same
order. Each term matches the corresponding primal shape, dtype and device.
An empty series evaluates only the primal.

### Sparse inputs

Python accepts `None` for any zero term. Rust's `jet_sparse` takes one row
per degree, with one `Option<Tensor>` per flattened input leaf. The final
argument selects the same factorial convention as `jet_with_options`.

```rust
use rivet_core::{Device, Result, Tensor, jet_sparse};

fn sparse_curve() -> Result<()> {
    let x = Tensor::full(2f64, (), &Device::Cpu)?;
    let rows = [vec![None], vec![Some(x.ones_like()?)], vec![None], vec![None]];
    let (_, terms) = jet_sparse(Tensor::square, &x, &rows, false)?;
    // (2 + t²)² = 4 + 4t² + t⁴
    assert_eq!(terms[1].to_scalar::<f64>()?, 4.);
    assert_eq!(terms[3].to_scalar::<f64>()?, 1.);
    Ok(())
}
```

A missing coefficient contributes no products. An input with all terms
missing passes through as its primal. Missing output terms are returned
as ordinary zero tensors matching that output. Rivet also recognizes
all-zero contiguous CPU seeds at entry. It never copies GPU seeds back
to the CPU for this check or reads an enclosing tracer's primal to
determine whether its derivative vanishes. Use `None` to mark zeros
explicitly on any device.

### Indexed series and transform composition

Use `jet_indexed` for sparse inputs and outputs. Each input leaf has a map
from positive degrees to tensors. A missing key means exact zero. An explicit
zero tensor keeps its key, so the signature does not depend on tensor data.
The order bounds the result even when the largest input degree is smaller.
Python defaults to ordinary coefficients for this API. Set
`factorial_scaled=True` for derivatives (factorials through 170 fit in f64).

```python
import rivet as rv

x = rv.Tensor(0.0, dtype="float64")
y, terms = rv.jet_indexed(lambda t: t.exp(), x, {400_000: x.ones_like()}, 1_000_000)
assert list(terms) == [400_000, 800_000]
```

Rust uses `jet_indexed(f, &primals, order, &series, factorial_scaled)`.
Each `JetTerms` is a sorted degree map. The returned vector contains one
map per flattened output leaf. Linear rules visit the union of active
degrees. Products visit pairs whose degree sum fits the truncation.
Analytic recurrences visit sums of active degrees, which can fill the
entire range for a degree-one seed.

Inside a Jet callback, `t.jet_parts()` returns a hashable `JetSpec` and
the primal followed by ordinary coefficient tensors in ascending degree
order. The spec records the truncation order and active degrees only.
A compilation cache must also account for the leaf shapes, dtypes and
devices. `spec.bind(leaves)` rebuilds in the active Jet of the same order,
including a later invocation. A batching pass can change the shape of
all leaves together. Enclosing differentiation layers are preserved.

The `vmap` and `jit` scopes can surround Jet or run inside its callback.
They disable data-dependent CPU seed pruning for the dense interface.
These scopes provide integration points for future executors. They do
not perform automatic batching or code generation.

### Jet tracing and dispatch

A nonempty series installs one `TransformKind::Jet` frame regardless of
order. Each active tensor carries a `JetTracer` with its primal and a
`TaylorSeries` of ordinary coefficients. The internal coefficient of
degree k is the k-th derivative divided by k factorial. The default API
divides on entry and multiplies on exit. In ordinary coefficient mode
both conversions are skipped. A constant has a symbolic `ZeroSeries`
and needs no current trace layer.
Calling `primal()` removes the entire current Jet layer while preserving
outer transformations. Nested invocations have separate frame IDs.

The typed `bind` path dispatches to the primitive's static `JetRule`.
Inspect it with `OpId::Exp.primitive().jet_kind` or
`rv.Primitive("exp").jet_kind`.
In `define_ops!`, a primitive with `jvp(Custom)` must also declare its
Taylor strategy. For example, `exp` declares `jvp(Custom) jet(Recurrence)`,
`gather` uses `jet(Linear)`, and `einsum` uses `jet(Composite)`. Other
strategies inherit the matching Taylor policy unless explicitly overridden.
The compiler checks the typed rule for the actual input, parameter and
output types. Taylor dispatch never starts a JVP. An explicit outer
`jvp` or `grad` can still differentiate the coefficient computations.

| Rust strategy | Python value | Count | Series propagation |
| --- | --- | ---: | --- |
| `Linear` | `linear` | 140 | Apply the local linear map to each term, with masks, selection indices and tie weights taken at the primal. |
| `Bilinear` | `bilinear` | 12 | Take the Cauchy product, skipping pairs with a missing coefficient. |
| `Recurrence` | `recurrence` | 105 | Use a primitive-specific recurrence or Taylor identity and retain the backend primal. |
| `Composite` | `composite` | 28 | Decompose into operations that each propagate their own series. |
| `Zero` | `zero` | 63 | Discard perturbations for locally constant or discrete outputs. |
| `Independent` | `independent` | 14 | Evaluate without tensor inputs. |
| `NonDifferentiable` | `non_differentiable` | 19 | Reject traced operands for exclusive updates. |

Inverse trigonometric functions, hyperbolic inverses, erf, GELU and ELU
compute coefficients directly. Softmax and log-softmax start from backend
weights, then propagate the exponential series and its normalization mass.
Log-sum-exp shifts logits by the backend primal before exponentiation.
For a known slope, the rule integrates its Taylor series multiplied by
the derivative of the input curve. Products reduce a balanced tree of
polynomials, so repeated zero factors retain their mixed terms. Convolution
uses a Cauchy product of the signal and kernel, adding the bias once per
order. Matrix solves subtract all known lower-order products before solving
with the primal matrix. QR, SVD and symmetric eigendecomposition enforce
orthogonality at every order. Determinants use Jacobi's identity and switch
to a characteristic polynomial recurrence when inversion reports a singular
pivot. The latter can lose precision for large matrices.

Derivative mode can overflow or underflow during scaling. If a present
term needs a factorial beyond the F64 range, Rivet returns an error.
Ordinary coefficient mode avoids this bound. The coefficient tensors
still have the precision and range of their dtype.
Use F64 for numerical checks. Operation support still depends on the
backend of every constituent primitive.

## Review of primitive rules

The registry requires an explicit strategy for all 381 built-ins.
The review below groups the rules by their dependence on the primal.
The count includes atomic operations, their named variants and composites.
It does not imply smoothness at every input or support on every backend.

| Families | Count | Higher-order behavior and limits |
| --- | ---: | --- |
| construction, factories, sampling | 21 | Factories and draws have no input derivative. Meshgrid and Cartesian grid propagate the coordinate directions. |
| access, view, convert, slice, join, padding | 37 | Reindex, reshape, transfer and concatenate each direction. Integer casts stop gradients. Constant fills have zero derivative. |
| index, advanced, masks, sequence, counts | 57 | Fixed indices and masks select linear paths. Duplicate contributions accumulate. Selected sets and histogram membership must stay locally fixed. Auto-range edges follow finite extrema. |
| elementwise, numerics, basic | 106 | Smooth rules preserve the dependence of coefficients on the primal. Power at exponent zero retains the mixed partial for positive bases. Piecewise functions use the selected branch. |
| reductions, ordering | 60 | Products exclude one factor using a multiplication tree, including at zeros. Cumulative products use multiplication. Sort and order statistics follow the local permutation. Ties, zero variance and NaN boundaries require care. |
| matmul, linear, contractions | 22 | Products differentiate both factors. Even vector norms use odd polynomial numerators to preserve derivatives at zero components. Norms at the origin and normalization thresholds need a convention. |
| linalg | 52 | Matrix solves and factorizations differentiate their defining identities. Singular solves, rank loss, repeated eigenvalues or singular values and sign changes of vectors can invalidate higher derivatives. Exclusive updates reject tracers. |
| spatial, spectral | 22 | Convolutions and windowed transforms vary both factors. Bilinear sampling retains image-coordinate cross terms. Pooling and interpolation depend on locally fixed winners or cells. |
| quantization | 4 | Codes and integer zero points are discrete. Calibration differentiates the active range, and dequantization differentiates the scale. |

For exact strategy information, inspect `Primitive.jvp_kind`. The registry
has 79 linear, 12 bilinear, 27 composite and 167 custom entries. Another
63 return zero tangents, 14 have no tensor inputs and 19 are exclusive
updates. These last three categories have no nonzero higher-order rule.

[Higher-order tests](../tests/test_tensor_higher_order.py) compare nested
gradients and Taylor derivatives against a polynomial fit to primal values.
[Primitive tests](../tests/test_tensor_jvp_rules.py) use an eleven-point
finite-difference stencil along curved input paths. Test points avoid
singularities and branch changes. The [Rust tests](../crates/rivet-core/tests/higher_order.rs)
also check exact polynomial derivatives, mixed blocks and callback counts.
