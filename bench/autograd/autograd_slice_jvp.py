"""Measure nested JVP on a slice with a growing output axis."""

from statistics import median
from timeit import repeat

import numpy as np

from rivet import Tensor
from rivet.autograd import grad, jvp


def measure(n):
    x = Tensor.from_numpy(np.linspace(0.1, 0.4, n))
    v = x.ones_like()

    def f(t):
        return t[1:].square().sum()

    def run():
        return grad(lambda a: jvp(f, a, v)[1])(x)

    np.testing.assert_array_equal(run().numpy(), [0] + [2] * (n - 1))
    print(n, "median_us", median(repeat(run, repeat=5, number=10)) * 1e5)


if __name__ == "__main__":
    for width in (16, 128, 512):
        measure(width)
