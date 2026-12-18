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
one, zero = x.ones_like(), x.zeros_like()
y, terms = rv.jet(lambda t: t.powf(3.), x, [one, zero, zero])
# y = 8, derivatives = [12, 12, 6]

_, terms = rv.jet(lambda a, b: a * b, (x, x), ([one, zero], [one, zero]))
# (2 + t)² has first derivative 4 and second derivative 2
```

Python takes one list or tuple of terms per input and returns one list per
output. Rust takes a slice of input structures ordered by degree and returns
a vector of output structures ordered by degree. Every input has the same
order. Each term matches the corresponding primal shape, dtype and device.
An empty series evaluates only the primal.

Linear rules propagate each derivative separately. Bilinear rules use
binomial convolution. Division, powers, exponentials, logarithms,
trigonometric functions and several activations have direct coefficient
recurrences. Other rules compose through shared nested JVP layers. At
high orders those paths can be expensive. Derivatives and factorials can
overflow, especially in low precision. Use F64 for numerical checks.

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
