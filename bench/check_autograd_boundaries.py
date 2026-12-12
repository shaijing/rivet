"""Compare real power boundaries and saturation tails against CPU JAX x64."""

import json
import math

import jax
import jax.numpy as jnp
import numpy as np

from rivet import Tensor
from rivet.autograd import grad, make_ir


def numbers(values):
    return [float(x) if np.isfinite(x) else str(float(x)) for x in values]


def power():
    x = np.array([0.0, -0.0, 0.0, 0.0, 0.0, -2.0, 2.0])
    y = np.array([0.5, 1.0, 2.0, 0.0, -1.0, 2.0, 0.0])
    args = Tensor.from_numpy(x), Tensor.from_numpy(y)

    def loss(a, b):
        return (a**b).sum()

    ref = jax.grad(loss, argnums=(0, 1))(jnp.asarray(x), jnp.asarray(y))
    eager = grad(loss, (0, 1))(*args)
    staged = make_ir(loss, *args).grad()
    result = {
        "base": numbers(x),
        "exponent": numbers(y),
        "jax": [numbers(v) for v in ref],
    }
    for name, values in (
        ("eager", eager),
        ("ir", staged(*args)),
        ("native", staged.compile()(*args)),
    ):
        for g, e in zip(values, eager, strict=True):
            np.testing.assert_allclose(g.numpy(), e.numpy(), rtol=1e-14, atol=0.0)
        np.testing.assert_array_equal(values[1].numpy()[:3], ref[1][:3])
        result[name] = [numbers(v.numpy()) for v in values]
    return result


def tails(name, reference, scale):
    x = np.array([-40.0 / scale, 40.0 / scale])
    op = getattr(Tensor, name)
    result = {"x": numbers(x)}
    for order in range(1, 4):
        op = grad(op)
        reference = jax.grad(reference)
        actual = np.array([op(Tensor(float(z))).item() for z in x])
        expected = (
            math.exp(-40.0)
            * scale ** (order + 1)
            * np.array([1.0, (-1.0) ** (order - 1)])
        )
        np.testing.assert_allclose(actual, expected, atol=0.0, rtol=1e-13)
        result[str(order)] = {
            "rivet": numbers(actual),
            "jax": numbers(jax.vmap(reference)(jnp.asarray(x))),
        }
    return result


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    print(
        json.dumps(
            {
                "jax": jax.__version__,
                "backend": jax.default_backend(),
                "pow": power(),
                "sigmoid": tails("sigmoid", jax.nn.sigmoid, 1),
                "tanh": tails("tanh", jnp.tanh, 2),
            },
            allow_nan=False,
            indent=2,
        )
    )
