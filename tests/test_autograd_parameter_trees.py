"""Nested differentiable parameters, static metadata, aliases and transforms."""

import gc
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    Linearization,
    Pullback,
    TreeSpec,
    grad,
    hessian,
    hvp,
    jacfwd,
    jacrev,
    jvp,
    linearize,
    no_grad,
    tree_flatten,
    value_and_grad,
    vjp,
)


def params():
    x = Tensor(2.0).require_grad()
    tree = OrderedDict(
        unused=Tensor(3.0), config=(2.0, None, "train", True, 1), params=[x, {"b": x}]
    )
    tree.move_to_end("unused")
    return tree


def direction(a=3.0, b=5.0):
    return OrderedDict(
        config=(None,) * 5, params=[Tensor(a), {"b": Tensor(b)}], unused=Tensor(7.0)
    )


def loss(tree):
    a, other = tree["params"]
    assert tree["config"] == (2.0, None, "train", True, 1)
    return tree["config"][0] * (a * other["b"] + 0.5 * a.square())


def assert_values(tree, expected):
    assert isinstance(tree, OrderedDict)
    assert list(tree) == ["config", "params", "unused"]
    assert tree["config"] == (None,) * 5
    assert tuple(v.item() for v in tree_flatten(tree)[0]) == expected


def test_paths_configuration_and_aliases_roundtrip():
    p = params()
    leaves, spec = tree_flatten(p)
    assert isinstance(spec, TreeSpec)
    assert spec.paths == ('$["params"][0]', '$["params"][1]["b"]', '$["unused"]')
    assert spec.aliases == (0, 0, 2)
    assert leaves[0] is leaves[1]
    nested = spec.unflatten(leaves)
    assert nested["params"][0] is nested["params"][1]["b"]
    assert nested["params"][0].same_storage(p["params"][0])
    assert list(nested) == list(p)
    p["params"].clear()
    restored = loss(nested)
    assert restored.requires_grad and restored.detach().item() == 12.0
    with pytest.raises(ValueError, match="expected 3"):
        spec.unflatten(leaves[:-1])
    with pytest.raises(TypeError):
        spec.unflatten([1, 2, 3])
    with pytest.raises(TypeError):
        tree_flatten({1: Tensor(2.0)})
    with pytest.raises(TypeError):
        tree_flatten(object())
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError, match="acyclic"):
        tree_flatten(cyclic)
    scalar = Tensor(1.0)
    scalar_leaves, spec = tree_flatten(scalar)
    assert not scalar.is_uniquely_owned()
    del scalar_leaves
    assert scalar.is_uniquely_owned()
    assert spec.paths == ("$",)


def test_structured_grad_aliases_aux_and_unselected_config():
    p = params()
    x = p["params"][0]
    x.backward()
    value, g = value_and_grad(loss)(p)
    assert value.item() == 12.0
    assert_values(g, (8.0, 4.0, 0.0))
    assert x.grad.item() == 1.0
    marker = object()

    def objective(t, metadata, scale, *, flag):
        assert metadata is marker and flag
        z = scale * loss(t)
        return z, OrderedDict(prediction=z, info=t["config"])

    (value, aux), (ds, dp) = value_and_grad(objective, (2, 0), has_aux=True)(
        p, marker, Tensor(3.0), flag=True
    )
    assert value.item() == 36.0 and ds.item() == 12.0
    assert isinstance(aux, OrderedDict) and not aux["prediction"].requires_grad
    assert aux["info"] == p["config"]
    assert_values(dp, (24.0, 12.0, 0.0))
    (one,) = grad(loss, (0,))(p)
    assert_values(one, (8.0, 4.0, 0.0))
    with pytest.raises(ValueError):
        grad(loss)({"name": "no tensors"})


def test_nested_vjp_and_batched_pullback():
    p = params()
    result, pb = vjp(lambda t: OrderedDict(total=loss(t), parts=[t["params"][0]]), p)
    assert isinstance(pb, Pullback) and isinstance(result, OrderedDict)
    assert result["total"].item() == 12.0
    seed = OrderedDict(parts=[Tensor(3.0)], total=Tensor(2.0))
    assert_values(pb(seed), (19.0, 8.0, 0.0))
    batch = pb.batched(
        OrderedDict(parts=[Tensor([3.0, 1.0])], total=Tensor([2.0, -1.0])), chunk_size=1
    )
    assert batch["config"] == (None,) * 5
    np.testing.assert_array_equal(batch["params"][0].numpy(), [19.0, -7.0])
    np.testing.assert_array_equal(batch["params"][1]["b"].numpy(), [8.0, -4.0])
    _, pb = vjp(lambda t, z: loss(t) * z, p, Tensor(3.0))
    dp, dz = pb.apply_scalar()
    assert_values(dp, (24.0, 12.0, 0.0))
    assert dz.item() == 12.0


@pytest.mark.parametrize("transform", [jacrev, jacfwd])
def test_jacobian_output_tree_contains_selected_input_tree(transform):
    p = params()

    def f(t, bias, *, scale):
        a, other = t["params"]
        return {"a": [loss(t) * scale + bias, (a + other["b"],)], "name": "test"}

    blocks = transform(f, (1, 0), chunk_size=2)(p, Tensor(1.0), scale=3.0)
    assert blocks["name"] is None
    db, dp = blocks["a"][0]
    assert db.item() == 1.0
    assert_values(dp, (24.0, 12.0, 0.0))
    db, dp = blocks["a"][1][0]
    assert db.item() == 0.0
    assert_values(dp, (1.0, 1.0, 0.0))


def test_hvp_hessian_and_direction_configuration():
    p = params()
    h = hessian(loss, chunk_size=1, max_bytes=72)(p)
    assert h["config"] == (None,) * 5
    assert_values(h["params"][0], (2.0, 2.0, 0.0))
    assert_values(h["params"][1]["b"], (2.0, 0.0, 0.0))
    assert_values(h["unused"], (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="max_bytes"):
        hessian(loss, max_bytes=71)(p)
    d = direction()
    assert_values(hvp(loss, p, d), (16.0, 6.0, 0.0))
    assert_values(hvp(loss, (p,), (d,)), (16.0, 6.0, 0.0))
    values, tangents = jvp(lambda t: (loss(t), "train"), p, d)
    assert values[0].item() == 12.0 and values[1] == "train"
    assert tangents[0].item() == 44.0 and tangents[1] is None
    d["config"] = (2.0, None, None, None, None)
    with pytest.raises(TypeError, match="static"):
        jvp(loss, p, d)


def test_linearization_is_independent_of_python_containers_and_callback():
    class Forward:
        def __init__(self):
            self.calls = 0

        def __call__(self, p, x):
            self.calls += 1
            return [loss(p) * x, {"name": "train", "factor": x}]

    f = Forward()
    ref = weakref.ref(f)
    p = params()
    output, linear = linearize(f, p, Tensor(2.0))
    assert isinstance(linear, Linearization) and f.calls == 1
    assert output[0].item() == 24.0
    output.clear()
    p.clear()
    del f
    gc.collect()
    assert ref() is None
    with pytest.raises(ValueError):
        linear(direction())
    with pytest.raises(AutogradError) as caught:
        linear(direction(), Tensor([1.0]))
    assert caught.value.kind == "SeedMismatch"

    def apply(i):
        derivative = linear(direction(), Tensor(float(i)))
        assert derivative[1]["name"] is None and derivative[1]["factor"].item() == i
        return derivative[0].item()

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(apply, range(12))) == [88.0 + 12.0 * i for i in range(12)]


@pytest.mark.parametrize("transform", [jacrev, jacfwd, hessian])
def test_error_contract_and_recovery(transform):
    for size in (0, -1, True):
        with pytest.raises(ValueError):
            transform(loss, chunk_size=size)
    p = params()
    error = LookupError("transform failed")

    def fail(_):
        raise error

    with no_grad(), pytest.raises(LookupError) as caught:
        transform(fail)(p)
    assert caught.value is error
    assert_values(grad(loss)(p), (8.0, 4.0, 0.0))


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_parameter_tree_numerics_against_frameworks(framework):
    p = params()
    args = np.array([2.0, 2.0, 3.0])
    d = np.array([3.0, 5.0, 7.0])
    if framework == "torch":
        torch = pytest.importorskip("torch")

        def energy(x):
            return 2 * (x[0] * x[1] + 0.5 * x[0] ** 2)

        t = torch.tensor(args)
        g = torch.func.grad(energy)(t).numpy()
        hv = torch.autograd.functional.hvp(energy, t, torch.tensor(d))[1].numpy()
    else:
        jax = pytest.importorskip("jax")
        x64 = (
            jax.enable_x64
            if hasattr(jax, "enable_x64")
            else jax.experimental.enable_x64
        )
        with x64():
            g, hv = jax.jvp(
                jax.grad(lambda x: 2 * (x[0] * x[1] + 0.5 * x[0] ** 2)), (args,), (d,)
            )
            g, hv = np.asarray(g), np.asarray(hv)
    assert_values(grad(loss)(p), tuple(g))
    assert_values(hvp(loss, p, direction()), tuple(hv))
    leaves, spec = tree_flatten(p)
    for h in (1e-5, 1e-6):

        def evaluate(step):
            t = spec.unflatten(
                [x + step * float(v) for x, v in zip(leaves, d, strict=True)]
            )
            return np.array([v.item() for v in tree_flatten(grad(loss)(t))[0]])

        np.testing.assert_allclose(
            (evaluate(h) - evaluate(-h)) / (2 * h), hv, atol=1e-7, rtol=1e-7
        )


def test_pullback_of_structured_gradient_accepts_configuration_holes():
    p = params()
    gradient, pull = vjp(grad(loss), p)
    assert_values(gradient, (8.0, 4.0, 0.0))
    assert_values(pull(direction()), (16.0, 6.0, 0.0))
    bad = direction()
    bad["config"] = (Tensor(1.0), None, None, None, None)
    with pytest.raises(TypeError, match="static"):
        pull(bad)
