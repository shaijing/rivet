"""Cross-check the direct AD fixture on CPU without an optional skip path."""

import json
import platform
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
import torch

from rivet import Tensor, autograd

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads(
    (ROOT / "crates/rivet-core/tests/fixtures/direct_ad.json").read_text()
)


def loss(x, b, unused):
    z = x + b
    return (z * z).sum()


def verify(name, value, dy, g, arrays):
    np.testing.assert_equal(float(value), DATA["y"])
    np.testing.assert_equal(float(dy), DATA["dy"])
    for actual, expected in zip(
        g, [DATA["cx"], DATA["cb"], np.zeros_like(DATA["unused"])], strict=True
    ):
        np.testing.assert_array_equal(
            np.asarray(actual), np.asarray(expected, dtype=np.float64), strict=True
        )
    adjoint = sum(np.vdot(np.asarray(x), d) for x, d in zip(g, arrays, strict=True))
    assert adjoint == DATA["inner"] == 2 * dy
    print(name, float(value), float(dy), float(adjoint))


def main():
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    print(
        platform.python_version(),
        jax.__version__,
        jaxlib.__version__,
        torch.__version__,
    )
    a = tuple(np.asarray(DATA[k], dtype=np.float64) for k in ("x", "b", "unused"))
    d = tuple(np.asarray(DATA[k], dtype=np.float64) for k in ("dx", "db", "unused"))
    seed = np.asarray(2.0, dtype=np.float64)
    for name, api, convert in (
        ("JAX", jax, jnp.asarray),
        ("torch.func", torch.func, torch.from_numpy),
    ):
        x = tuple(map(convert, a))
        y, dy = api.jvp(loss, x, tuple(map(convert, d)))
        _, pull = api.vjp(loss, *x)
        verify(name, y, dy, pull(convert(seed)), d)
    args = tuple(map(Tensor.from_numpy, a))
    directions = tuple(map(Tensor.from_numpy, d))
    p = autograd.make_ir(loss, *args).linearize()
    for label, (value, mapping) in [
        ("tape", autograd.linearize(loss, *args)),
        ("SSA", p(*args)),
    ]:
        dy = mapping(*directions)
        g = autograd.linear_transpose(mapping).apply(Tensor.from_numpy(seed))
        verify(label, value.item(), dy.item(), [x.numpy() for x in g], d)
    for step in (1e-5, 1e-6):
        plus = loss(*(x + step * v for x, v in zip(a, d, strict=True)))
        minus = loss(*(x - step * v for x, v in zip(a, d, strict=True)))
        approx = (plus - minus) / (2 * step)
        print("central difference", step, approx, abs(approx - DATA["dy"]))
        np.testing.assert_allclose(approx, DATA["dy"], atol=1e-8, rtol=0)
    torch_args = tuple(torch.from_numpy(x).requires_grad_() for x in a)
    for n in (1, 2):
        result = loss(*torch_args)
        result.backward()
        for t, key in zip(torch_args[:2], ("cx", "cb"), strict=True):
            np.testing.assert_array_equal(t.grad.numpy(), np.asarray(DATA[key]) * n / 2)
    assert torch_args[2].grad is None
    print("torch two independent backward passes matched")


if __name__ == "__main__":
    main()
