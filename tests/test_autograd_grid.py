"""Grid Jacobians and mixed second derivatives use the forward cell and padding."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import grad


@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("corners", [False, True])
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_grid_mixed_hessian(padding, corners, layout):
    rng = np.random.default_rng(62)
    image = Tensor.from_numpy(rng.normal(size=(2, 2, 4, 3))).transpose(2, 3)
    if layout == "nhwc":
        image = image.movedim(1, -1)
    grid = Tensor.from_numpy(rng.uniform(-1.8, 1.8, size=(2, 3, 4, 2))).transpose(1, 2)
    args = (image, grid)
    directions = tuple(Tensor.from_numpy(rng.normal(size=t.shape)) for t in args)
    opts = {"layout": layout, "padding_mode": padding, "align_corners": corners}

    def energy(x, q):
        return x.grid_sample_2d(q, **opts).square().sum()

    df = grad(energy, (0, 1))

    def project(x, q):
        dx, dq = df(x, q)
        return (dx * directions[0]).sum() + (dq * directions[1]).sum()

    hv = grad(project, (0, 1))(*args)
    for h in [1e-5, 1e-6]:
        plus = tuple(a + h * d for a, d in zip(args, directions, strict=True))
        minus = tuple(a - h * d for a, d in zip(args, directions, strict=True))
        slope = (energy(*plus) - energy(*minus)) / (2 * h)
        np.testing.assert_allclose(
            project(*args).item(), slope.item(), rtol=1e-5, atol=1e-7
        )
        for v, g1, g2 in zip(hv, df(*plus), df(*minus), strict=True):
            np.testing.assert_allclose(
                v.numpy(), ((g1 - g2) / (2 * h)).numpy(), rtol=1e-5, atol=1e-7
            )


@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_grid_torch_coordinate_and_input(padding, mode, dtype):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(46)
    a = rng.normal(size=(3, 4, 5)).astype(dtype)
    coords = rng.uniform(-2.5, 2.5, size=(3, 5, 2)).astype(dtype)
    coords[1] = coords[0]
    raw = rng.normal(size=(3, 5, 3)).astype(dtype)
    opts = {"padding_mode": padding, "mode": mode, "align_corners": False}
    x, q = Tensor.from_numpy(a), Tensor.from_numpy(coords)
    g = Tensor.from_numpy(raw).transpose(1, 2)
    dx, dq = grad(lambda t, r: (t.grid_sample_2d(r, **opts) * g).sum(), (0, 1))(x, q)
    ta = torch.tensor(a, requires_grad=True)
    tq = torch.tensor(coords, requires_grad=True)
    out = torch.nn.functional.grid_sample(ta[None], tq[None], **opts)
    out[0].backward(torch.from_numpy(raw).transpose(1, 2))
    tol = 5e-6 if dtype == "float32" else 1e-12
    for result, expected in ((dx, ta.grad), (dq, tq.grad)):
        np.testing.assert_allclose(result.numpy(), expected.numpy(), rtol=tol, atol=tol)


def test_grid_nearest_and_boundary_selection():
    x = Tensor([[[1.0, 2.0], [3.0, 4.0]]])
    q = Tensor([[[-1.0, -1.0], [1.0, 1.0], [-1.0, -1.0]]])
    for mode in ["nearest", "bilinear"]:

        def sample(a, b, mode=mode):
            return a.grid_sample_2d(
                b, padding_mode="border", align_corners=True, mode=mode
            )

        dx, dq = grad(lambda a, b, sample=sample: sample(a, b).sum(), (0, 1))(x, q)
        np.testing.assert_array_equal(dx.numpy(), [[[2.0, 0.0], [0.0, 1.0]]])
        np.testing.assert_array_equal(dq.numpy(), np.zeros(q.shape))


def test_grid_first_and_second_against_jax():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    rng = np.random.default_rng(16)
    a = rng.normal(size=(2, 3))
    q = rng.uniform(-0.8, 0.8, size=(2, 3, 2))
    directions = (rng.normal(size=a.shape), rng.normal(size=q.shape))

    def ref(image, grid):
        sx = grid[..., 0] + 1.0
        sy = (grid[..., 1] + 1.0) / 2
        i = jnp.floor(sx).astype(int)
        wx = sx - i
        lower = image[0, i] * (1 - wx) + image[0, i + 1] * wx
        upper = image[1, i] * (1 - wx) + image[1, i + 1] * wx
        return jnp.square(lower * (1 - sy) + upper * sy).sum()

    with jax.enable_x64():
        expected = jax.jvp(jax.grad(ref, (0, 1)), (a, q), directions)
    x, t = Tensor.from_numpy(a), Tensor.from_numpy(q)
    h, k = map(Tensor.from_numpy, directions)
    df = grad(
        lambda u, v: (
            u.unsqueeze(0).grid_sample_2d(v, align_corners=True).square().sum()
        ),
        (0, 1),
    )

    def projected(u, v):
        dx, dt = df(u, v)
        return (dx * h).sum() + (dt * k).sum()

    for result, reference in zip(
        (df(x, t), grad(projected, (0, 1))(x, t)), expected, strict=True
    ):
        for value, exact in zip(result, reference, strict=True):
            np.testing.assert_allclose(value.numpy(), exact, rtol=1e-12, atol=1e-12)


def test_zero_padding_uses_right_derivative_at_integer_center():
    x = Tensor([[[1.0, 3.0], [7.0, 9.0]]])
    q = Tensor([[[-1.0, -1.0], [1.0, 1.0]]])
    dq = grad(lambda t: x.grid_sample_2d(t, align_corners=True).sum())(q)
    np.testing.assert_array_equal(dq.numpy(), [[[1.0, 3.0], [-4.5, -4.5]]])


def test_repeated_grid_transpose_on_bilinear_cell():
    from itertools import permutations

    image = Tensor([[[1.0, 2.0], [3.0, 8.0]]], dtype="float64")
    right = Tensor([[[1.0, 0.0]]], dtype="float64")
    down = Tensor([[[0.0, 1.0]]], dtype="float64")

    def sample(a, x, y):
        return (a * image).grid_sample_2d(x * right + y * down).sum()

    t = Tensor(0.125, dtype="float64")
    for order in permutations(range(3)):
        f = sample
        for position in order:
            f = grad(f, position)
        assert f(t, t, t).item() == 4

    def loss(v):
        return sample(v, v, v).square()

    f = loss
    for _ in range(6):
        f = grad(f)
    assert f(t).item() == 720 * 16
