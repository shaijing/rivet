"""Emit deterministic CPU cases for comparing independently built Rivet revisions."""

import numpy as np

from rivet import Tensor
from rivet.autograd import checkpoint, cond, make_ir


def shared(x):
    return (x.square() + x.square().sin()).sum()


def remat(x):
    return checkpoint(lambda a: a.sin().square(), x).sum()


def main():
    for dtype in ("float64", "float32"):
        for n in (0, 1, 8, 128):
            x = Tensor(np.linspace(-1, 1, n), dtype=dtype)
            for f in (shared, remat):
                p = make_ir(f, x)
                for y in (
                    p(x),
                    p.grad()(x)[0],
                    p.jvp()(x, x)[1],
                    p.freeze()(x),
                    p.compile()(x),
                    p.linearize_ir().grad(x)[0],
                ):
                    print(y.numpy().tobytes().hex())
        for value in (0.0, 2.0):
            x = Tensor(value, dtype=dtype)
            p = make_ir(lambda t: cond(t, lambda v: v.sin(), lambda v: v.cos(), t), x)
            print(p(x).item(), p.grad()(x)[0].item(), p.grad().grad()(x)[0].item())


if __name__ == "__main__":
    main()
