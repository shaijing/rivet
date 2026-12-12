"""Compare selected nested derivatives on the CPU in Rivet, JAX and PyTorch."""

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
import torch

from rivet import Tensor, autograd

# Names are in application order, from the innermost transform outwards.
CASES = (
    ("grad", "jvp", "vjp"),
    ("value_and_grad", "jacrev", "hvp"),
    ("vjp", "jacfwd", "value_and_grad"),
    ("jacfwd", "grad", "jacrev"),
    ("jacrev", "hvp", "jacfwd"),
    ("hvp", "vjp", "grad"),
    ("jvp", "hessian", "vjp"),
    ("hessian", "hessian", "hessian"),
    ("grad", "grad", "linearize"),
)


def transform(api, name, f):
    if name == "value_and_grad":
        if api is torch.func:
            return lambda x: sum(api.grad_and_value(f)(x))
        return lambda x: sum(api.value_and_grad(f)(x))
    if name == "jvp":
        if api is autograd:
            return lambda x: api.jvp(f, x, 2 * x)[1]
        return lambda x: api.jvp(f, (x,), (2 * x,))[1]
    if name == "vjp":
        if api is autograd:
            return lambda x: api.vjp(f, x)[1](x**2)
        return lambda x: api.vjp(f, x)[1](x**2)[0]
    if name == "linearize":
        return lambda x: api.linearize(f, x)[1](-x)
    if name == "hvp":
        if api is autograd:
            return lambda x: api.hvp(f, x, x**2)
        return lambda x: api.jvp(api.grad(f), (x,), (x**2,))[1]
    return getattr(api, name)(f)


def evaluate(api, array):
    point = array(np.array(1.25))
    for case in CASES:
        fn = lambda x: x**7
        for name in case:
            fn = transform(api, name, fn)
        yield case, fn(point)

    a = array(np.array([[0.5, -2, 3], [2, -1, 1]]))
    x = array(np.array([-2.0, 1.5, 3.0]))

    def model(t):
        return (a @ t) ** 3

    for outer, inner in ((api.jacrev, api.jacfwd), (api.jacfwd, api.jacrev)):
        second = outer(inner(model))
        yield (
            (inner.__name__, outer.__name__, "grad"),
            api.grad(lambda t, second=second: second(t).sum())(x),
        )

    args = tuple(
        map(
            array,
            (
                np.arange(1.0, 7.0).reshape(3, 2).T,
                np.array([2.0, -1.0, 0.5]),
                np.arange(-1.0, 5.0).reshape(3, 2).T,
                np.arange(2.0, -4.0, -1.0).reshape(3, 2).T,
            ),
        )
    )

    def objective(t, weight, direction, seed):
        def push(z):
            def cubic(q):
                return weight * q**3

            if api is torch.func:
                # PyTorch 2.14 linearize opens a forward-AD dual level
                # inside jacfwd and raises "Nested forward mode AD is not
                # supported". Use the equivalent one-direction JVP here.
                return api.jvp(cubic, (z,), (direction,))[1]
            return api.linearize(cubic, z)[1](direction)

        answer = api.vjp(push, t)[1](seed)
        return (answer if api is autograd else answer[0]).sum()

    for i, g in enumerate(api.grad(objective, argnums=(0, 1, 2, 3))(*args)):
        yield ("mixed", i), g
    yield (
        ("mixed", "seed", "direction"),
        api.jacfwd(api.grad(objective, argnums=3), argnums=2)(*args),
    )


def main():
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    print(
        "JAX", jax.__version__, "jaxlib", jaxlib.__version__, "torch", torch.__version__
    )
    actual = {
        key: value.numpy() for key, value in evaluate(autograd, Tensor.from_numpy)
    }
    for api, make in ((jax, jnp.asarray), (torch.func, torch.tensor)):
        if api is torch.func:
            print("PyTorch mixed blocks use jvp. Scalar cases also cover linearize.")
        errors = {}
        for key, result in evaluate(api, make):
            ref = np.asarray(result)
            np.testing.assert_allclose(
                actual[key], ref, strict=True, rtol=2e-13, atol=1e-14, err_msg=str(key)
            )
            errors[key] = float(np.max(np.abs(actual[key] - ref)))
        assert errors.keys() == actual.keys()
        worst = max(errors, key=errors.get)
        print(
            api.__name__,
            len(errors),
            "results, worst absolute error",
            errors[worst],
            worst,
        )


if __name__ == "__main__":
    main()
