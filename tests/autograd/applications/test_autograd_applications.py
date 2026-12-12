"""Independent closed-form checks of the CPU F64 application workloads."""

from pathlib import Path
from runpy import run_path

import numpy as np

from rivet import Tensor, autograd

# Exercise the exact benchmark functions with either pytest entry point.
_APPS = run_path(
    str(Path(__file__).resolve().parents[3] / "bench/autograd/autograd_applications.py")
)


def tensor(x):
    return Tensor.from_numpy(np.asarray(x, dtype=np.float64))


def check(problem, expected, gradients):
    fn, inputs = problem
    args = tuple(t.require_grad() for t in inputs)
    before = [t.detach().numpy().copy() for t in args]
    value, actual = autograd.value_and_grad(fn, tuple(range(len(args))))(*args)
    assert value.shape == () and value.dtype == "float64"
    np.testing.assert_allclose(value.item(), expected, rtol=2e-13, atol=1e-14)
    for t, old, g, want in zip(args, before, actual, gradients, strict=True):
        assert not g.requires_grad and t.grad is None
        np.testing.assert_array_equal(t.detach().numpy(), old)
        np.testing.assert_allclose(
            g.numpy(), np.asarray(want), strict=True, rtol=2e-13, atol=1e-14
        )


def test_poisson_parameter_gradients_include_spatial_mixed_partials():
    problem = _APPS["poisson"](autograd, Tensor.sin, tensor)
    a, w, b = (t.numpy() for t in problem[1])
    t = np.array([[0.25], [0.5], [0.75]])
    endpoints = np.array([[0.0], [1.0]])
    phase = w * t + b
    s, c = np.sin(phase), np.cos(phase)
    se, ce = np.sin(w * endpoints + b), np.cos(w * endpoints + b)
    residual = (a * w**2 * s).sum(1, keepdims=True) - np.pi**2 * np.sin(np.pi * t)
    boundary = (a * se).sum(1, keepdims=True)
    objective = (residual**2).mean() + 0.5 * (boundary**2).mean()
    # Differentiate -u'' = sum_j a_j w_j^2 sin(w_j t + b_j) analytically.
    local = (w**2 * s, a * (2 * w * s + t * w**2 * c), a * w**2 * c)
    edge = (se, a * endpoints * ce, a * ce)
    expected = [
        2 * (residual * dr).mean(0) + (boundary * du).mean(0)
        for dr, du in zip(local, edge, strict=True)
    ]
    check(problem, objective, expected)


def test_quartic_curvature_gradient_with_respect_to_parameters_and_direction():
    problem = _APPS["curvature"](autograd, tensor)
    w, d = (t.numpy() for t in problem[1])
    a = np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.5]])
    r = a @ w - np.array([1.0, 0.5, -0.5])
    h = a.T @ np.diag(3 * r**2) @ a + 0.1 * np.eye(2)
    action = h @ d
    objective = (
        0.25 * (r**4).sum()
        + 0.05 * w @ w
        + 0.02 * (h**2).sum()
        + 0.03 * action @ action
    )
    # Each row contributes 6 r_i (a_i ⊗ a_i ⊗ a_i) to the third
    # derivative. Contract it with H and (Hd) d^T separately.
    weight = 0.04 * np.diag(a @ h @ a.T) + 0.06 * (a @ action) * (a @ d)
    dw = a.T @ (r**3 + 6 * r * weight) + 0.1 * w
    dd = 0.06 * h.T @ action
    check(problem, objective, (dw, dd))


def five_step_reference(a, b, valid, target, initial):
    # Encode the affine recurrence as one transition on (w, velocity, 1).
    # The upper right block of [[M, dM], [0, M]]^5 is D(M^5)[dM].
    n = initial.size
    identity = np.eye(n)
    lr, mu, decay = 0.1, 0.5, 0.2
    velocity = np.column_stack((a.T @ a + decay * identity, mu * identity, -a.T @ b))
    m = np.eye(2 * n + 1)
    m[n : 2 * n] = velocity
    m[:n] -= lr * velocity
    result = np.linalg.matrix_power(m, 5)
    start = np.r_[initial, np.zeros(n), 1.0]
    residual = valid @ (result @ start)[:n] - target
    adjoint = valid.T @ residual
    gradients = [result[:n, :n].T @ adjoint]
    for index in range(3):
        dm = np.zeros_like(m)
        if index == 0:
            dm[:n] = -velocity
        else:
            column = n if index == 1 else 0
            dm[n : 2 * n, column : column + n] = identity
            dm[:n] = -lr * dm[n : 2 * n]
        block = np.block([[m, dm], [np.zeros_like(m), m]])
        delta = np.linalg.matrix_power(block, 5)[:n, 2 * n + 1 :]
        gradients.append(adjoint @ delta @ start)
    return 0.5 * residual @ residual, gradients


def test_five_step_validation_hypergradients_match_matrix_power():
    problem = _APPS["meta"](autograd, tensor)
    expected, gradients = five_step_reference(
        np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.5]]),
        np.array([1.0, 0.5, -0.5]),
        np.array([[0.5, 1.0], [1.0, -0.5]]),
        np.array([0.25, -1.0]),
        problem[1][0].numpy(),
    )
    check(problem, expected, gradients)


def test_scalar_application_cases_shared_with_rust():
    def pde(a):
        t = tensor(0.5)

        def field(z):
            return a * z**3

        return (autograd.grad(autograd.grad(field))(t) + field(t)) ** 2

    c = 6 * 0.5 + 0.5**3
    check((pde, (tensor(2),)), 4 * c**2, (4 * c**2,))

    def penalty(x, v):
        def energy(t):
            return t**4

        return autograd.hessian(energy)(x) ** 2 + autograd.hvp(energy, x, v) ** 2

    check(
        (penalty, (tensor(2), tensor(0.5))),
        144 * 2.0**4 * 1.25,
        (576 * 2.0**3 * 1.25, 288 * 0.5 * 2.0**4),
    )

    def valid(w, lr, mu, decay):
        velocity = None
        for _ in range(5):
            g = autograd.grad(lambda t: 0.5 * (t - 3) ** 2)(w)
            w, velocity = autograd.sgd_step(
                w, g, lr, velocity=velocity, momentum=mu, weight_decay=decay
            )
        return 0.5 * (w + 1) ** 2

    expected, gradients = five_step_reference(
        np.eye(1), np.array([3.0]), np.eye(1), np.array([-1.0]), np.array([1.0])
    )
    check(
        (valid, tuple(map(tensor, (1.0, 0.1, 0.5, 0.2)))),
        expected,
        (gradients[0].item(), *gradients[1:]),
    )
