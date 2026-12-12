"""End-to-end CPU F64 AD probes. Every case has an analytic and a JAX oracle.

Run from the project root with a release extension and JAX installed.
Each workload/backend pair uses a separate process for memory accounting.
An exception, missing dependency, invalid value or tolerance breach fails the run.
"""

import argparse
import json
import math
import multiprocessing
import os
import platform
import resource
import sys

# Apply to every spawned process before it imports vendor libraries.
for key in (
    "RAYON_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
from autograd_applications import curvature, measure, meta, poisson, regression

from rivet import Generator, Tensor, autograd

SEED = 417
RTOL = 2e-10
ATOL = 2e-12


def numbers(x):
    return np.asarray(x, dtype=np.float64)


class Backend:
    def __init__(self, mode):
        self.native = mode.startswith("rivet")
        self.compiled = mode.endswith(".jit")
        if self.native:
            self.ad = autograd
            self.sin = Tensor.sin
            self.stack = Tensor.stack
            self.scan = autograd.scan
            self.array = lambda v: Tensor.from_numpy(numbers(v))
            self.sync = lambda v: v
        else:
            import jax
            import jax.numpy as jnp

            jax.config.update("jax_enable_x64", True)
            self.ad = jax
            self.sin = jnp.sin
            self.stack = jnp.stack
            self.scan = jax.lax.scan
            self.array = lambda v: jnp.asarray(v, dtype=jnp.float64)
            self.sync = jax.block_until_ready

    def all_grads(self, f, n):
        run = self.ad.value_and_grad(f, argnums=tuple(range(n)))

        def evaluate(*xs):
            y, grads = run(*xs)
            return (y, *grads)

        return evaluate


def pinn(b):
    loss, args = poisson(b.ad, b.sin, b.array, scale=2)
    x = np.linspace(0.0, 1.0, 8)[1:-1, None]
    x_device = b.array(x)
    a, w, c = (
        np.linspace(1.0, -0.5, 4) / 2,
        np.linspace(2.0, 3.0, 4),
        np.linspace(0.25, -0.25, 4),
    )
    # Independently differentiate the analytic spatial second derivative.
    s = np.sin(x * w + c)
    cos = np.cos(x * w + c)
    r = s @ (a * w**2) - np.pi**2 * np.sin(np.pi * x[:, 0])
    ends = np.array([[0.0], [1.0]])
    boundary = np.sin(ends * w + c)
    val = boundary @ a
    d2 = (s * w**2, a * (2 * w * s + x * w**2 * cos), a * w**2 * cos)
    d0 = (boundary, ends * a * np.cos(ends * w + c), a * np.cos(ends * w + c))
    expected = {"loss": np.mean(r * r) + 0.5 * np.mean(val * val)}
    for name, h, y in zip(("amplitude", "frequency", "bias"), d2, d0, strict=True):
        expected[name] = 2 * (r @ h) / len(x) + (val @ y) / 2
    expected["mixed_dxx_dw"] = -d2[1].sum(0)

    def summed_laplace(freq):
        network = lambda u: (args[0] * b.sin(freq * u + args[2])).sum()
        first = b.ad.grad(network)
        return b.ad.grad(lambda u: first(u).sum())(x_device).sum()

    mixed = b.ad.grad(summed_laplace)
    full = b.all_grads(loss, 3)
    return lambda a, w, c: (*full(a, w, c), mixed(w)), args, expected, None


def regularizer(b, kind):
    scale = 4
    a, y, w = regression(numbers, scale)
    d = np.linspace(-1.5, 0.25, w.size)
    r = a @ w - y
    h = 3 * a.T @ (r[:, None] ** 2 * a) + 0.1 * np.eye(w.size)
    hv = h @ d
    # Contractions of the analytic third derivative of the quartic.
    dw_h = 0.24 * a.T @ (r * np.sum((a @ h) * a, axis=1))
    dw_v = 0.36 * a.T @ (r * (a @ d) * (a @ hv))
    dd = 0.06 * h @ hv
    h_loss = 0.02 * np.sum(h * h)
    v_loss = 0.03 * (hv @ hv)
    aa, yy = b.array(a), b.array(y)

    def energy(t):
        return 0.25 * ((aa @ t - yy) ** 4).sum() + 0.05 * (t**2).sum()

    def penalty(t, v):
        if kind == "dense":
            return 0.02 * (b.ad.hessian(energy)(t) ** 2).sum()
        if b.native:
            action = b.ad.hvp(energy, t, v)
        else:
            action = b.ad.jvp(b.ad.grad(energy), (t,), (v,))[1]
        return 0.03 * (action**2).sum()

    loss = penalty
    args = b.array(w), b.array(d)
    if kind == "both":
        loss, args = curvature(b.ad, b.array, scale=scale)
        value = 0.25 * np.sum(r**4) + 0.05 * (w @ w) + h_loss + v_loss
        dw = a.T @ (r**3) + 0.1 * w + dw_h + dw_v
    elif kind == "dense":
        value, dw, dd = h_loss, dw_h, np.zeros_like(d)
    else:
        value, dw = v_loss, dw_v
    expected = {"loss": value, "parameters": dw, "direction": dd}
    info = {
        "features": w.size,
        "dense_hessian_output_bytes": 0 if kind == "hvp" else h.nbytes,
    }
    return b.all_grads(loss, 2), args, expected, lambda: info


def learning(b, kind):
    loss, args = meta(b.ad, b.array)
    a, y, w = regression(numbers, 1)
    valid = numbers([[0.5, 1.0], [1.0, -0.5]])
    target = numbers([0.25, -1.0])
    lr, momentum, decay = 0.1, 0.5, 0.2
    # Propagate all five sensitivity columns through the affine recurrence.
    velocity = np.zeros_like(w)
    dw = np.eye(2, 5)
    dv = np.zeros_like(dw)
    for _ in range(5):
        dv = momentum * dv + (a.T @ a + decay * np.eye(2)) @ dw
        dv[:, 3] += velocity
        dv[:, 4] += w
        velocity = momentum * velocity + a.T @ (a @ w - y) + decay * w
        dw -= lr * dv
        dw[:, 2] -= velocity
        w = w - lr * velocity
    residual = valid @ w - target
    g = dw.T @ valid.T @ residual
    expected = {
        "loss": 0.5 * residual @ residual,
        "initial": g[:2],
        "learning_rate": g[2],
        "momentum": g[3],
        "decay": g[4],
    }
    if kind == "scan":
        a, y, valid, target = map(b.array, (a, y, valid, target))
        update = b.ad.grad(lambda z: 0.5 * ((a @ z - y) ** 2).sum())
        zeros = b.array([0.0, 0.0])
        steps = b.array(np.arange(5))

        def train(initial, rate, momentum, decay):
            def step(carry, _):
                x, v = carry[0], carry[1]
                v = momentum * v + update(x) + decay * x
                x = x - rate * v
                return b.stack([x, v]), x

            final, _ = b.scan(step, b.stack([initial, zeros]), steps)
            return 0.5 * ((valid @ final[0] - target) ** 2).sum()

        loss = train
    return b.all_grads(loss, 4), args, expected, None


def batched_model(b, offset=0.0):
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(4, 8, 3))
    target = rng.normal(size=(4, 8))
    w = rng.normal(size=3)
    bias = 0.3 + offset
    r = x @ w + bias - target
    expected = {"loss": 0.5 * r**2, "weights": r[..., None] * x, "bias": r}
    params = {"weights": b.array(w), "bias": b.array(bias)}

    def example(p, obs, y):
        z = (p["weights"] * obs).sum() + p["bias"] - y
        return 0.5 * z * z

    model = b.ad.value_and_grad(example)
    for _ in range(2):
        model = b.ad.vmap(model, in_axes=(None, 0, 0))

    def run(p, x, y):
        loss, g = model(p, x, y)
        return loss, g["weights"], g["bias"]

    return run, (params, b.array(x), b.array(target)), expected, None


def implicit(b, kind):
    if kind == "linear":
        a = numbers([[2.0, 1.0], [0.0, 3.0]])
        rhs = numbers([4.0, 6.0])
        x = np.linalg.solve(a, rhs)
        dual = np.linalg.solve(a.T, x)
        expected = {"loss": 0.5 * x @ x, "matrix": -np.outer(dual, x), "rhs": dual}

        def solve(m, r):
            z = 0.0 * r
            for _ in range(60):
                z = z + 0.25 * (r - m(z))
            return z

        def loss(m, r):
            if b.native:
                z = b.ad.custom_linear_solve(
                    lambda v, a: a @ v,
                    r,
                    solve,
                    solve,
                    params=(m,),
                    rtol=1e-11,
                    atol=1e-12,
                )
            else:
                z = b.ad.lax.custom_linear_solve(lambda v: m @ v, r, solve, solve)
            return 0.5 * (z * z).sum()

        args = b.array(a), b.array(rhs)
    else:
        p = math.atanh(0.5) - 0.125
        expected = {"root": 0.5, "parameter": 12.0 / 13.0, "initial_guess": 0.0}

        def solve(f, x):
            for _ in range(32):
                x = x - f(x)
            return x

        # The transpose rule needs a denominator independent of the tangent RHS.
        one = b.array(1.0)
        tangent = lambda op, r: r / op(one)

        def loss(q, x):
            if b.native:
                return b.ad.custom_root(
                    lambda z, p: z - (0.25 * z + p).tanh(),
                    x,
                    solve,
                    tangent,
                    tangent,
                    params=(q,),
                    rtol=1e-11,
                    atol=1e-12,
                )
            return b.ad.lax.custom_root(
                lambda z: z - b.ad.numpy.tanh(0.25 * z + q), x, solve, tangent
            )

        args = b.array(p), b.array(0.2)
    return b.all_grads(loss, 2), args, expected, None


def sequence(b, kind):
    n = 512
    rng = Generator(SEED)

    def noise():
        return Tensor.rand((n,), dtype="float64", generator=rng)

    data = noise().numpy().copy()
    final_state = rng.state
    samples = b.array(data)
    initial = 0.25
    alpha = 0.975
    state, loss, grad = initial, 0.0, 0.0
    for i, u in enumerate(data, 1):
        state = alpha * state + u - 0.5
        loss += state * state / n
        grad += 2 * state * alpha**i / n
    expected = {"loss": state + loss, "initial": alpha**n + grad}

    def block(x, xs):
        def step(c, u):
            z = alpha * c + u - 0.5
            return z, z * z

        last, ys = b.scan(step, x, xs)
        return last + ys.mean()

    def model(x):
        return block(x, samples)

    def wrap(f):
        if kind == "plain":
            return f
        if b.native:
            return lambda x: autograd.checkpoint(f, x)
        return b.ad.checkpoint(f)

    def audit():
        if not b.native:
            return {"length": n}
        calls = []

        def replay(x):
            calls.append(1)
            return block(x, noise())

        rng.set_state(SEED)
        x = b.array(initial).require_grad()
        y = wrap(replay)(x)
        saved = sum(node.snapshot_bytes for node in y.graph().nodes)
        assert rng.state == final_state and len(calls) == 1
        np.testing.assert_allclose(
            y.detach().item(), expected["loss"], rtol=RTOL, atol=ATOL
        )
        for _ in range(2):
            value = y.gradients().get(x).item()
            np.testing.assert_allclose(value, expected["initial"], rtol=RTOL, atol=ATOL)
            assert rng.state == final_state
        assert len(calls) == (3 if kind == "checkpoint" else 1)
        return {
            "length": n,
            "snapshot_bytes_sum": saved,
            "forward_and_two_reverse_calls": len(calls),
            "generator_after_forward": final_state,
            "generator_after_two_reverse": rng.state,
        }

    # Identical noise is passed to both backends for fair timing. The
    # separate audit draws inside the rematerialized function itself.
    return b.all_grads(wrap(model), 1), (b.array(initial),), expected, audit


def extension(b, offset=0.0):
    x = np.linspace(-1.2, 1.3, 32) + offset

    # Purposely distinct from 2x to detect accidental fallback.
    @b.ad.custom_jvp
    def op(t):
        return t * t

    @op.defjvp
    def rule(primals, tangents):
        (t,) = primals
        (v,) = tangents
        return op(t), 3.0 * t * t * v

    first = b.ad.grad(op)
    second = b.ad.grad(first)
    third = b.ad.grad(second)
    run = b.ad.vmap(lambda t: (op(t), first(t), second(t), third(t)))
    expected = {
        "value": x * x,
        "first": 3.0 * x * x,
        "second": 6.0 * x,
        "third": np.full_like(x, 6.0),
    }
    return run, (b.array(x),), expected, None


CASES = {
    "pinn": pinn,
    "curvature_hvp": lambda b: regularizer(b, "hvp"),
    "curvature_dense": lambda b: regularizer(b, "dense"),
    "curvature_both": lambda b: regularizer(b, "both"),
    "meta_unrolled": lambda b: learning(b, "unroll"),
    "meta_scan": lambda b: learning(b, "scan"),
    "batched_model": batched_model,
    "implicit_linear": lambda b: implicit(b, "linear"),
    "implicit_root": lambda b: implicit(b, "root"),
    "sequence_plain": lambda b: sequence(b, "plain"),
    "sequence_checkpoint": lambda b: sequence(b, "checkpoint"),
    "extension": extension,
}


def worker(job):
    name, mode, runs, calls = job
    b = Backend(mode)
    run, args, expected, audit = CASES[name](b)
    if b.compiled:
        run = b.ad.jit(run)
    b.sync(args)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    values, cold, steady = measure(run, args, b.sync, runs, calls)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {}
    for (key, ref), actual in zip(expected.items(), values, strict=True):
        value = actual.numpy() if b.native else np.asarray(actual)
        reference = numbers(ref)
        assert np.isfinite(value).all(), (name, mode, key)
        np.testing.assert_allclose(
            value,
            reference,
            rtol=RTOL,
            atol=ATOL,
            strict=True,
            err_msg=f"{name} {mode} {key}",
        )
        result[key] = value
    details = {} if audit is None else audit()
    if b.compiled:
        # Reuse the original specialization with a new batch or parameter leaf.
        _, shifted, fresh, _ = CASES[name](b, offset=0.25)
        second = b.sync(run(*shifted))
        for value, ref in zip(second, fresh.values(), strict=True):
            np.testing.assert_allclose(
                value.numpy() if b.native else np.asarray(value),
                ref,
                rtol=RTOL,
                atol=ATOL,
                strict=True,
            )
        details["fresh_input_checked"] = True
        if b.native:
            assert run.cache_size == 1
            details["specializations"] = run.cache_size
    metrics = {
        "cold_us": round(cold, 3),
        "median_us": round(steady, 3),
        "peak_rss_kib": peak,
        "peak_growth_kib": peak - before,
        **details,
    }
    return result, expected, metrics


def errors(result, reference):
    report = {}
    for key, value in result.items():
        ref = numbers(reference[key])
        np.testing.assert_allclose(
            value, ref, rtol=RTOL, atol=ATOL, strict=True, err_msg=key
        )
        absolute = np.abs(value - ref)
        i = int(absolute.argmax())
        report[key] = {"max_abs": float(absolute.flat[i]), "worst_flat_index": i}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    args = parser.parse_args()
    if min(args.runs, args.calls) < 1:
        parser.error("runs and calls must be positive")
    os.sched_setaffinity(0, {args.cpu})
    from importlib.metadata import version

    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "machine": platform.machine(),
                "jax": version("jax"),
                "jaxlib": version("jaxlib"),
                "cpu": args.cpu,
                "seed": SEED,
                "dtype": "float64",
                "threads": 1,
                "runs": args.runs,
                "calls": args.calls,
                "rtol": RTOL,
                "atol": ATOL,
            }
        ),
        flush=True,
    )
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        previous = {}
        # Keep both comparison runs in dependency order even for a custom subset.
        paired = {"meta_scan": "meta_unrolled", "sequence_checkpoint": "sequence_plain"}
        selected = set(args.cases)
        selected.update(paired[k] for k in args.cases if k in paired)
        for name in CASES:
            if name not in selected:
                continue
            modes = ["rivet", "jax"]
            if name in ("batched_model", "extension"):
                modes += ["rivet.jit", "jax.jit"]
            row = {"case": name, "measurements": {}}
            outputs = {}
            for mode in modes:
                try:
                    values, expected, metrics = pool.apply(
                        worker, ((name, mode, args.runs, args.calls),)
                    )
                except Exception:
                    print(
                        f"failed case={name}, mode={mode}", file=sys.stderr, flush=True
                    )
                    raise
                outputs[mode] = values
                row["measurements"][mode] = {
                    **metrics,
                    "analytic_errors": errors(values, expected),
                }
            row["outputs"] = {k: v.tolist() for k, v in outputs["rivet"].items()}
            row["jax_errors"] = errors(outputs["rivet"], outputs["jax"])
            if "rivet.jit" in outputs:
                row["compiled_errors"] = errors(
                    outputs["rivet.jit"], outputs["jax.jit"]
                )
                row["rivet_compile_delta"] = errors(
                    outputs["rivet.jit"], outputs["rivet"]
                )
            if name in paired:
                baseline = previous[paired[name]]
                row["rivet_variant_delta"] = errors(outputs["rivet"], baseline["rivet"])
                if name == "sequence_checkpoint":
                    assert (
                        row["measurements"]["rivet"]["snapshot_bytes_sum"]
                        < baseline["metrics"]["snapshot_bytes_sum"]
                    )
            previous[name] = {
                "rivet": outputs["rivet"],
                "metrics": row["measurements"]["rivet"],
            }
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
