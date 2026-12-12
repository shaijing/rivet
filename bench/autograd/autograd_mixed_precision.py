"""Compare dense CPU matrix training precision, saved bytes and execution time."""

import argparse
import os
import statistics
import timeit
from contextlib import nullcontext

import numpy as np

from rivet import Tensor, autograd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    if min(args.size, args.runs) < 1:
        parser.error("positive size and runs required")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    print(args, "RAYON_NUM_THREADS", os.getenv("RAYON_NUM_THREADS"))
    n = args.size
    rng = np.random.default_rng(327)
    a, b, seed = [rng.uniform(-0.25, 0.25, (n, n)).astype("float32") for _ in range(3)]
    x, y, g = [t.astype("float64") for t in (a, b, seed)]
    reference = (x @ y, g @ y.T, x.T @ g)

    def timed(run):
        run()
        samples = timeit.repeat(run, number=32, repeat=args.runs)
        return round(statistics.median(samples) * 1e6 / 32, 3)

    print(
        "dtype forward_us build_us reverse_us master_B snapshot_B grad_B output_rel_l2 grad_rel_l2"
    )
    modes = ["float64", "float32"]
    if hasattr(autograd, "autocast"):
        modes.extend(["float16", "bfloat16"])
    for mode in modes:
        inputs = (x, y, g) if mode == "float64" else (a, b, seed)
        lhs, rhs, cotangent = [Tensor.from_numpy(t) for t in inputs]
        left, right = lhs.require_grad(), rhs.require_grad()
        context = (
            autograd.autocast(mode)
            if mode in ("float16", "bfloat16")
            else nullcontext()
        )
        with context:
            root = left @ right
            _, pb = autograd.vjp(Tensor.__matmul__, lhs, rhs)
            forward = timed(lambda l=lhs, r=rhs: l @ r)
            build = timed(lambda l=left, r=right: l @ r)
        backward = timed(lambda pull=pb, s=cotangent: pull(s))
        da, db = pb(cotangent)
        actual = (root.detach().numpy(), da.numpy(), db.numpy())
        errors = [
            np.linalg.norm((v - r).ravel()) / np.linalg.norm(r.ravel())
            for v, r in zip(actual, reference, strict=True)
        ]
        snapshots = sum(node.snapshot_bytes for node in root.graph().nodes)
        print(
            mode,
            forward,
            build,
            backward,
            left.logical_bytes + right.logical_bytes,
            snapshots,
            da.logical_bytes + db.logical_bytes,
            f"{errors[0]:.6g}",
            f"{max(errors[1:]):.6g}",
        )


if __name__ == "__main__":
    main()
