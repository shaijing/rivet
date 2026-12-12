"""Compare complete CPU F64 loss-and-gradient calls on three differentiable workloads.

Run with a release Rivet extension, JAX and PyTorch installed. Inputs are fixed.
Timing excludes input conversion and numerical checks. It includes each forward
and backward call, with explicit synchronization for JAX. The first call and
steady samples are reported separately.
"""

import argparse
import os
from statistics import median
from time import perf_counter_ns

import numpy as np

from rivet import Tensor, autograd


def poisson(ad, sin, array, scale=1):
    """A sine network solves -u'' = pi^2 sin(pi x), with zero endpoint values."""
    grid = np.linspace(0, 1, 3 * scale + 2)[1:-1, None]
    x = array(grid)
    forcing = array(np.pi**2 * np.sin(np.pi * grid))
    ends = array([[0.0], [1.0]])

    def loss(amplitude, frequency, bias):
        def network(t):
            return (amplitude * sin(frequency * t + bias)).sum(1)

        # Rows are independent, so summing their outputs before each
        # gradient recovers the diagonal spatial partials in one sweep.
        slope = ad.grad(lambda t: network(t).sum())
        laplacian = ad.grad(lambda t: slope(t).sum())(x)
        residual = -laplacian - forcing
        return (residual**2).mean() + 0.5 * (network(ends) ** 2).mean()

    width = 2 * scale
    return loss, (
        array(np.linspace(1.0, -0.5, width) / scale),
        array(np.linspace(2.0, 3.0, width)),
        array(np.linspace(0.25, -0.25, width)),
    )


def regression(array, scale):
    if scale > 1:
        rng = np.random.default_rng(417)
        return (
            array(rng.normal(size=(3 * scale, 2 * scale)) / np.sqrt(3 * scale)),
            array(rng.normal(size=3 * scale)),
            array(rng.normal(size=2 * scale)),
        )
    return (
        array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.5]]),
        array([1.0, 0.5, -0.5]),
        array([0.25, -0.75]),
    )


def curvature(ad, array, scale=1):
    """A quartic regression loss with dense and directional curvature penalties."""
    a, b, w = regression(array, scale)

    def energy(t):
        return 0.25 * ((a @ t - b) ** 4).sum() + 0.05 * (t**2).sum()

    def loss(t, d):
        h = ad.hessian(energy)(t)
        if ad is autograd:
            action = ad.hvp(energy, t, d)
        else:
            action = ad.jvp(ad.grad(energy), (t,), (d,))[1]
        return energy(t) + 0.02 * (h**2).sum() + 0.03 * (action**2).sum()

    return loss, (w, array(np.linspace(-1.5, 0.25, 2 * scale)))


def meta(ad, array, scale=1):
    """Optimize validation error through five momentum SGD training steps."""
    train, target, w = regression(array, scale)
    if scale == 1:
        valid = array([[0.5, 1.0], [1.0, -0.5]])
        held_out = array([0.25, -1.0])
    else:
        rng = np.random.default_rng(418)
        valid = array(rng.normal(size=(2 * scale, 2 * scale)) / np.sqrt(2 * scale))
        held_out = array(rng.normal(size=2 * scale))
    training_grad = ad.grad(lambda t: 0.5 * ((train @ t - target) ** 2).sum())

    def loss(initial, lr, momentum, decay):
        param, velocity = initial, None
        for _ in range(5):
            g = training_grad(param)
            if ad is autograd:
                param, velocity = ad.sgd_step(
                    param,
                    g,
                    lr,
                    velocity=velocity,
                    momentum=momentum,
                    weight_decay=decay,
                )
            else:
                previous = 0.0 if velocity is None else velocity
                velocity = momentum * previous + g + decay * param
                param = param - lr * velocity
        return 0.5 * ((valid @ param - held_out) ** 2).sum()

    return loss, (w, array(0.1), array(0.5), array(0.2))


def workloads(ad, sin, array, scale):
    yield "poisson", poisson(ad, sin, array, scale)
    yield "curvature", curvature(ad, array, scale)
    yield "meta", meta(ad, array, scale)


def measure(run, inputs, sync, runs, calls):
    start = perf_counter_ns()
    result = sync(run(*inputs))
    first = (perf_counter_ns() - start) / 1000
    sync(run(*inputs))
    times = []
    for _ in range(runs):
        start = perf_counter_ns()
        for _ in range(calls):
            sync(run(*inputs))
        times.append((perf_counter_ns() - start) / (1000 * calls))
    return result, first, median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument(
        "--scale",
        type=int,
        default=1,
        help="Multiply the base 3 collocation/training rows and 2 hidden units/features. Larger regression cases use seeds 417 and 418.",
    )
    args = parser.parse_args()
    if min(args.calls, args.runs, args.scale) < 1:
        parser.error("scale, calls and runs must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})

    import jax
    import jax.numpy as jnp
    import jaxlib
    import torch

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    torch.set_num_threads(1)
    print(
        args,
        "JAX",
        jax.__version__,
        "jaxlib",
        jaxlib.__version__,
        "torch",
        torch.__version__,
    )
    print(
        "CPU F64",
        "Rayon",
        os.getenv("RAYON_NUM_THREADS"),
        "OpenBLAS",
        os.getenv("OPENBLAS_NUM_THREADS"),
    )
    print("backend case first_us median_us max_abs_vs_rivet objective gradients")
    results = {}
    for name, ad, sin, factory in (
        ("rivet", autograd, Tensor.sin, Tensor.from_numpy),
        ("torch.func", torch.func, torch.sin, torch.tensor),
        ("jax", jax, jnp.sin, jnp.asarray),
        ("jax.jit", jax, jnp.sin, jnp.asarray),
    ):

        def array(data, factory=factory):
            return factory(np.asarray(data, dtype=np.float64))

        for case, (loss, inputs) in workloads(ad, sin, array, args.scale):
            positions = tuple(range(len(inputs)))
            if ad is torch.func:
                run = ad.grad_and_value(loss, argnums=positions)
            else:
                run = ad.value_and_grad(loss, argnums=positions)
            if name == "jax.jit":
                run = jax.jit(run)
            sync = jax.block_until_ready if ad is jax else lambda x: x
            result, first, steady = measure(run, inputs, sync, args.runs, args.calls)
            value, gradients = reversed(result) if ad is torch.func else result
            outputs = tuple(
                x.numpy() if ad is autograd else np.asarray(x)
                for x in (value, *gradients)
            )
            reference = results.setdefault(case, outputs)
            errors = []
            for i, (actual, expected) in enumerate(
                zip(outputs, reference, strict=True)
            ):
                if not np.isfinite(actual).all():
                    raise AssertionError((name, case, i, actual))
                np.testing.assert_allclose(
                    actual,
                    expected,
                    strict=True,
                    rtol=2e-11,
                    atol=2e-13,
                    err_msg=f"{name} {case} output {i}",
                )
                errors.append(float(np.max(np.abs(actual - expected))))
            print(
                name,
                case,
                round(first, 2),
                round(steady, 2),
                max(errors),
                outputs[0].item(),
                [g.tolist() for g in outputs[1:]],
                flush=True,
            )


if __name__ == "__main__":
    main()
