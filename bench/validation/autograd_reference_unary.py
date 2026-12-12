"""Check Rivet's nested derivatives against independent 60-digit mpmath references.

Run with .venv/bin/python bench/validation/autograd_reference_unary.py. This development
probe uses mpmath from the Torch dependency group only for reference values.
"""

from itertools import product
from math import comb, factorial, isfinite

import mpmath as m

from rivet import Tensor
from rivet.autograd import grad, jvp

CASES = {
    k: (lambda t, k=k: getattr(t, k)(), getattr(m, k))
    for k in [
        "exp",
        "expm1",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "atanh",
        "erf",
        "sigmoid",
        "sqrt",
        "log1p",
        "log",
    ]
}
CASES.update(
    {
        "acosh": (lambda x: (x + 1.0).acosh(), lambda x: m.acosh(1 + x)),
        "rsqrt": (lambda x: x.rsqrt(), lambda x: 1 / m.sqrt(x)),
        "recip": (lambda x: x.recip(), lambda x: 1 / x),
        "elu": (lambda x: (-x).elu(1.2), lambda x: 1.2 * m.expm1(-x)),
        "softplus": (lambda x: x.softplus(), lambda x: m.log(1 + m.exp(x))),
        "silu": (lambda x: x.silu(), lambda x: x * m.sigmoid(x)),
        "gelu_erf": (
            lambda x: x.gelu_erf(),
            lambda x: x * (1 + m.erf(x / m.sqrt(2))) / 2,
        ),
        "gelu": (
            lambda x: x.gelu(),
            lambda x: (
                x * (1 + m.tanh(m.sqrt(2 / m.pi) * (x + m.mpf("0.044715") * x**3))) / 2
            ),
        ),
        "sin_over_x": (lambda x: x.sin() / x, lambda x: m.sin(x) / x),
        "pow": (lambda x: x ** (x + 2.0), lambda x: x ** (x + 2)),
        "powf": (lambda x: x**4.2, lambda x: x**4.2),
        "exp_sin": (lambda x: x.sin().exp(), lambda x: m.exp(m.sin(x))),
        "sin_exp": (lambda x: x.exp().sin(), lambda x: m.sin(m.exp(x))),
        "poly": (lambda x: (1 + x) ** 4, lambda x: (1 + x) ** 4),
        "abs": (lambda x: x.abs(), abs),
        "deg2rad": (lambda x: x.deg2rad(), lambda x: x * m.pi / 180),
        "rad2deg": (lambda x: x.rad2deg(), lambda x: x * 180 / m.pi),
        "leaky_relu": (lambda x: (-x).leaky_relu(0.4), lambda x: -0.4 * x),
    }
)


def condition_scale(name, point, order, expected):
    if name != "sin_over_x":
        return 1 + abs(expected)
    # Leibniz terms cancel heavily near zero. Bound their absolute rounding
    # error individually and still report the error on the final result.
    return 1 + float(
        sum(
            abs(
                comb(order, i)
                * m.diff(m.sin, point, i)
                * factorial(order - i)
                / point ** (order - i + 1)
            )
            for i in range(order + 1)
        )
    )


def check(dtype):
    x = Tensor(0.4, dtype=dtype)
    point = m.mpf(x.item())
    one = Tensor(1.0, dtype=dtype)
    tolerance = 2e-12 if dtype == "float64" else 2e-5
    errors = {"grad": [], "mixed": []}
    failures = []

    def compare(name, modes, result, expected, group):
        actual = result.item()
        error = abs(actual - expected)
        scale = condition_scale(name, point, len(modes), expected)
        # Allow a few ulps per Leibniz term for cancellation without
        # allowing a missing derivative to pass as rounding noise.
        epsilon = 2.0 ** (-52 if dtype == "float64" else -23)
        budget = tolerance * (1 + abs(expected)) + 4 * epsilon * scale
        errors[group].append(
            (error / (1 + abs(expected)), name, modes, actual, expected, error / scale)
        )
        if (
            result.shape != ()
            or result.dtype != x.dtype
            or not isfinite(actual)
            or error > budget
        ):
            failures.append(
                (name, modes, actual, expected, result.dtype, result.shape, scale)
            )

    def forward(fn):
        return lambda t: jvp(fn, t, one)[1]

    for name, (fn, reference) in CASES.items():
        derivative = fn
        for n in range(1, 6):
            derivative = grad(derivative)
            expected = float(m.diff(reference, point, n))
            compare(name, "R" * n, derivative(x), expected, "grad")
            if n == 3:
                for modes in product("FR", repeat=n):
                    mixed = fn
                    for mode in modes:
                        mixed = forward(mixed) if mode == "F" else grad(mixed)
                    compare(name, "".join(modes), mixed(x), expected, "mixed")

    for group, results in errors.items():
        print(
            dtype,
            group,
            "count",
            len(results),
            "x",
            x.item(),
            "worst (relative to 1+|ref|, case, modes, actual, expected, conditioned)",
            max(results),
        )
    if failures:
        raise AssertionError((dtype, point, failures))


def check_partials():
    errors = []
    x, y = Tensor(1.7, dtype="float64"), Tensor(2.9, dtype="float64")
    point = (m.mpf(x.item()), m.mpf(y.item()))
    for name, fn in (("power", lambda a, b: a**b), ("division", lambda a, b: a / b)):
        for order in range(1, 7):
            for axes in product((0, 1), repeat=order):
                f = fn
                for axis in axes:
                    f = grad(f, axis)
                value = f(x, y)
                actual = value.item()
                expected = float(m.diff(fn, point, (axes.count(0), axes.count(1))))
                error = abs(actual - expected) / (1 + abs(expected))
                if value.dtype != x.dtype or value.shape != () or not error < 2e-12:
                    raise AssertionError(
                        (name, point, axes, actual, expected, value.dtype, value.shape)
                    )
                errors.append((error, name, axes, actual, expected))
    print(
        "float64 mixed partials",
        len(errors),
        "at",
        x.item(),
        y.item(),
        "worst",
        max(errors),
    )


if __name__ == "__main__":
    print("mpmath", m.__version__)
    with m.workdps(60):
        check("float64")
        check("float32")
        check_partials()
