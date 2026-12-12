"""Compare mapped per-example gradients, explicit loops and random sampling."""

import argparse
import os
import statistics
import timeit

from rivet import Generator, Tensor, autograd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--features", type=int, default=128)
    args = parser.parse_args()
    if min(args.features, args.batch, args.runs) < 1:
        parser.error("positive sizes and run count required")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    print(args, "RAYON_NUM_THREADS", os.getenv("RAYON_NUM_THREADS"))
    print("operation median_us")
    shape = (args.batch, args.features)
    x = Tensor.ones(shape)
    w = Tensor.ones((args.features,))
    df = autograd.grad(lambda t, b: (t * b).square().sum(), 1)

    def measure(name, fn, n=64):
        fn()
        samples = timeit.repeat(fn, number=n, repeat=args.runs)
        print(name, round(statistics.median(samples) * 1e6 / n, 3))

    def explicit():
        return Tensor.stack([df(x[i], w) for i in range(args.batch)])

    measure("loop_grad", explicit)
    rng = Generator(116)
    measure("rand", lambda: Tensor.rand(shape, generator=rng))
    measure("randn", lambda: Tensor.randn(shape, generator=rng))
    measure(
        "randperm", lambda: Tensor.randperm(args.batch * args.features, generator=rng)
    )
    measure("raw_word", rng.next_u64, 4096)
    if hasattr(autograd, "vmap"):
        batched = autograd.vmap(df, (0, None))
        assert (batched(x, w).numpy() == explicit().numpy()).all()
        measure("vmap_grad", lambda: batched(x, w))
        for mode in ("same", "different"):
            draw = autograd.vmap(lambda t: t.rand_like(generator=rng), randomness=mode)
            measure("vmap_rand_" + mode, lambda draw=draw: draw(x))


if __name__ == "__main__":
    main()
