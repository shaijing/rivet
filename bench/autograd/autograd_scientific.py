"""CPU F64 sensitivities for exponential growth and regularized curve fitting."""

import json
import math
from statistics import median
from time import perf_counter_ns

import numpy as np

from rivet import Tensor
from rivet.autograd import implicit_ridge, ode_solve, vjp


def measure(model, args, seed):
    def run():
        value, pull = vjp(model, *args)
        return value, pull(seed)

    value, gradients = run()
    tracked = model(*(arg.require_grad() for arg in args))
    nodes = tracked.graph().nodes
    durations = []
    for _ in range(7):
        start = perf_counter_ns()
        run()
        durations.append(perf_counter_ns() - start)
    return (
        value,
        gradients,
        {
            "vjp_us": median(durations) / 1000,
            "nodes": len(nodes),
            "snapshot_bytes": sum(node.snapshot_bytes for node in nodes),
        },
    )


def growth(tol, strategy):
    def integrate(y, k):
        return ode_solve(
            lambda t, state, rate: state * rate,
            y,
            0.0,
            1.0,
            params=[k],
            strategy=strategy,
            initial_steps=1,
            checkpoint_interval=3,
            rtol=tol,
            atol=tol * 0.01,
        )

    initial, rate = Tensor(1.5), Tensor(2.0)
    sol = integrate(initial.require_grad(), rate.require_grad())
    value, (dy, dk), cost = measure(
        lambda y, k: integrate(y, k).value, (initial, rate), Tensor(1.0)
    )
    exact = math.exp(2)
    return {
        "model": "growth",
        "strategy": strategy,
        "rtol": tol,
        "accepted": sol.accepted_steps,
        "rejected": sol.rejected_steps,
        "evaluations": sol.evaluations,
        "checkpoints": sol.checkpoints,
        "value_error": abs(value.item() - 1.5 * exact),
        "initial_error": abs(dy.item() - exact),
        "rate_error": abs(dk.item() - 1.5 * exact),
        **cost,
    }


def ridge(tol):
    # Recover polynomial coefficients from samples of a damped oscillation.
    t = np.linspace(-1.0, 1.0, 64)
    a = np.polynomial.chebyshev.chebvander(t, 11)
    b = np.cos(3 * t) * np.exp(-t)
    penalty = 0.5
    seed = np.linspace(-0.3, 1.0, a.shape[1])
    h = a.T @ a + penalty * np.eye(a.shape[1])
    x = np.linalg.solve(h, a.T @ b)
    q = np.linalg.solve(h, seed)
    design, observations = Tensor.from_numpy(a), Tensor.from_numpy(b)
    value, (da, db, dp), cost = measure(
        lambda u, v, p: implicit_ridge(u, v, p, rtol=tol, atol=tol * 0.01),
        (design, observations, Tensor(penalty)),
        Tensor.from_numpy(seed),
    )
    return {
        "model": "ridge",
        "rtol": tol,
        "value_error": float(np.max(np.abs(value.numpy() - x))),
        "design_error": float(
            np.max(np.abs(da.numpy() - (np.outer(b - a @ x, q) - np.outer(a @ q, x))))
        ),
        "observations_error": float(np.max(np.abs(db.numpy() - a @ q))),
        "penalty_error": float(abs(dp.item() + q @ x)),
        **cost,
    }


if __name__ == "__main__":
    for tolerance in (1e-3, 1e-6, 1e-9):
        for mode in ("unroll", "adjoint"):
            print(json.dumps(growth(tolerance, mode), allow_nan=False))
        print(json.dumps(ridge(tolerance), allow_nan=False))
