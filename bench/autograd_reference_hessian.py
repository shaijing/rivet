"""Compare CPU Hessian output trees, axes, dtypes and nested gradients with JAX x64."""

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from rivet import Tensor
from rivet.autograd import grad, hessian


def cases():
    rng = np.random.default_rng(1470)
    a = rng.uniform(-0.8, 0.8, (3, 2))
    b = rng.uniform(-0.7, 0.7, (3,))
    p = {"w": [jnp.asarray(a.T), {"bias": jnp.asarray(b)}]}
    r = {"w": [Tensor.from_numpy(a).t(), {"bias": Tensor.from_numpy(b)}]}

    def jax_fun(params):
        x, config = params["w"]
        y = config["bias"]
        z = jnp.sin(x * y) + x**2 * y
        return {"rows": [z.T, (z.sum(), z[0])], "empty": z[:0]}

    def rivet_fun(params):
        x, config = params["w"]
        y = config["bias"]
        z = (x * y).sin() + x.square() * y
        return {"rows": [z.t(), (z.sum(), z[0])], "empty": z[:0]}

    expected = jax.hessian(jax_fun)(p)
    for chunk in (1, 4, 32):
        yield (
            f"nested chunk={chunk}",
            expected,
            lambda chunk=chunk: hessian(rivet_fun, chunk_size=chunk)(r),
        )

    def penalty(h):
        return (h["rows"][0]["w"][0]["w"][1]["bias"] ** 2).sum()

    yield (
        "gradient through mixed block",
        jax.grad(lambda t: penalty(jax.hessian(jax_fun)(t)))(p),
        lambda: grad(lambda t: penalty(hessian(rivet_fun)(t)))(r),
    )

    def reference(x, y):
        return (x**2 * y).T

    def actual(x, y):
        return (x.square() * y).t()

    yield (
        "reversed argnums",
        jax.hessian(reference, argnums=(1, 0))(jnp.asarray(a.T), jnp.asarray(b)),
        lambda: hessian(actual, argnums=(1, 0))(r["w"][0], r["w"][1]["bias"]),
    )
    yield (
        "empty input",
        jax.hessian(lambda x: x.sum(axis=1))(jnp.zeros((2, 0))),
        lambda: hessian(lambda x: x.sum(1), max_bytes=0)(
            Tensor.zeros((2, 0), dtype="float64")
        ),
    )


def main():
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    print("JAX", jax.__version__, "jaxlib", jaxlib.__version__, "seed", 1470)
    errors = []
    for label, reference, run in cases():
        actual = run()
        if jax.tree.structure(reference) != jax.tree.structure(actual):
            raise AssertionError(
                (label, jax.tree.structure(actual), jax.tree.structure(reference))
            )
        pairs = zip(
            jax.tree.flatten_with_path(reference)[0],
            jax.tree.leaves(actual),
            strict=True,
        )
        for (path, target), result in pairs:
            expected, got = np.asarray(target), result.numpy()
            location = label + jax.tree_util.keystr(path)
            np.testing.assert_allclose(
                got, expected, strict=True, rtol=2e-12, atol=1e-14, err_msg=location
            )
            errors.append(
                (float(np.max(np.abs(got - expected), initial=0.0)), location)
            )
    print("leaves", len(errors), "worst absolute error and path", max(errors))


if __name__ == "__main__":
    main()
