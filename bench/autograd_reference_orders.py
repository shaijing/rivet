"""Check scalar higher derivatives against closed forms on a selected CPU backend."""

import argparse
import itertools
import math
import platform


def backend(name):
    if name == "jax":
        import jax
        import jax.numpy as jnp
        import jaxlib

        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_platforms", "cpu")
        print("jax", jax.__version__, "jaxlib", jaxlib.__version__)
        return jnp.float64, jnp.exp, jnp.sin, jax.grad, jax.jvp
    if name == "torch":
        import torch

        print("torch", torch.__version__)
        return (
            lambda x: torch.tensor(x, dtype=torch.float64, device="cpu"),
            torch.exp,
            torch.sin,
            torch.func.grad,
            torch.func.jvp,
        )

    from rivet import Tensor
    from rivet.autograd import grad, jvp

    return (
        lambda x: Tensor(x, dtype="float64"),
        Tensor.exp,
        Tensor.sin,
        grad,
        lambda f, args, tangents: jvp(f, args[0], tangents[0]),
    )


def check_linear_transpose(name):
    import numpy as np

    a = np.arange(6, dtype="float64").reshape(2, 3)
    x = np.arange(3, dtype="float64")
    y = np.array([1.0, -2.0])
    if name == "jax":
        import jax
        import jax.numpy as jnp

        transpose = jax.linear_transpose(lambda t: jnp.asarray(a) @ t, jnp.asarray(x))
        actual = np.asarray(transpose(jnp.asarray(y))[0])
    elif name == "torch":
        import torch

        _, transpose = torch.func.vjp(torch.from_numpy(a).matmul, torch.from_numpy(x))
        actual = transpose(torch.from_numpy(y))[0].numpy()
    else:
        from rivet import Tensor
        from rivet.autograd import linear_transpose

        matrix, primal, seed = map(Tensor.from_numpy, (a, x, y))
        actual = linear_transpose(matrix.matmul, primal)(seed)[0].numpy()
    np.testing.assert_array_equal(actual, a.T @ y, strict=True)
    print("linear transpose", actual)


def check(name):
    print("backend", name, "Python", platform.python_version())
    scalar, exp, sin, grad, jvp = backend(name)
    check_linear_transpose(name)
    errors = {}
    failures = []

    def compare(case, fn, inputs, expected):
        try:
            result = fn(*inputs)
        except RuntimeError as exc:
            failures.append((case, str(exc)))
            return type(exc).__name__
        if result.dtype != scalar(0.0).dtype or tuple(result.shape) != ():
            failures.append((case, result.dtype, result.shape))
            return "metadata mismatch"
        actual = result.item()
        errors[case] = abs(actual - expected)
        if not math.isclose(actual, expected, rel_tol=1e-13, abs_tol=1e-14):
            failures.append((case, actual, expected))
        return actual

    point = 0.5
    cycle = math.cos(point), -math.sin(point), -math.cos(point), math.sin(point)
    for label, fn, x, targets in (
        ("quartic", lambda t: t**4, 2.0, [32, 48, 48, 24, 0, 0]),
        ("exp", exp, point, [math.exp(point)] * 9),
        ("sin", sin, point, (cycle * 3)[:9]),
    ):
        values = []
        for order, target in enumerate(targets, 1):
            fn = grad(fn)
            values.append(compare((label, x, order), fn, (scalar(x),), target))
        print(label, x, values)

    a, b = 0.5, 0.25
    target = (2 * b + a * b**2) * math.exp(a * b)

    def product_exp(x, y):
        return exp(x * y)

    for axes in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
        fn = product_exp
        for axis in axes:
            fn = grad(fn, axis)
        result = compare(("mixed", a, b, axes), fn, (scalar(a), scalar(b)), target)
        print(axes, result)

    def forward(fn):
        return lambda x: jvp(fn, (x,), (scalar(1.0),))[1]

    for modes in itertools.product("FR", repeat=3):
        fn = sin
        for mode in modes:
            fn = forward(fn) if mode == "F" else grad(fn)
        result = compare(("sin", point, modes), fn, (scalar(point),), -math.cos(point))
        print("".join(modes), result)

    if errors:
        worst = max(errors, key=errors.get)
        print(len(errors), "numeric results, max_abs", errors[worst], "at", worst)
    if failures:
        for failure in failures:
            print("FAIL", failure)
        raise SystemExit(f"{len(failures)} failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("jax", "torch", "rivet"))
    check(parser.parse_args().backend)
