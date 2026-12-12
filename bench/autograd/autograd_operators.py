"""Release CPU timings for matrix-free maps and repeated directional derivatives."""

import argparse
import os
from resource import RUSAGE_SELF, getrusage
from statistics import median
from timeit import repeat

import numpy as np

from rivet import Tensor
from rivet.autograd import (
    directional_derivative,
    hessian_operator,
    hvp,
    jacobian_operator,
)


def measure(label, calls, fn):
    times = repeat(fn, number=calls, repeat=7)
    print(label, "median_us", round(1e6 * median(times) / calls, 3))


def compare(width):
    x = Tensor.from_numpy(np.linspace(-0.2, 0.2, width, dtype=np.float64))
    v = x.ones_like()
    calls = max(3, min(100, 262144 // width))

    def loss(t):
        return t.square().sum()

    h = hessian_operator(loss, x)
    j = jacobian_operator(Tensor.square, x)
    np.testing.assert_array_equal(h(v).numpy(), 2 * v.numpy())
    np.testing.assert_array_equal(j(v).numpy(), 2 * x.numpy())
    print("width", width, "dense_bytes", width * width * 8)
    measure("jacobian_reuse", calls, lambda: j(v))
    measure("hessian_reuse", calls, lambda: h(v))
    measure("hvp", calls, lambda: hvp(loss, x, v))
    print("process_peak_kib", getrusage(RUSAGE_SELF).ru_maxrss)


def contracted(order):
    x = Tensor(0.5, dtype="float64")
    directions = [x] * order

    def run():
        return directional_derivative(Tensor.exp, x, *directions)

    np.testing.assert_allclose(run().item(), np.exp(0.5) * 0.5**order, rtol=1e-13)
    measure(f"exp_order_{order}", 20, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    for n in (16, 4096, 131072):
        compare(n)
    for k in (1, 2, 4, 8, 10):
        contracted(k)
