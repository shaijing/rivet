"""Auxiliary results and declared keyword slots across function transforms."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

from rivet import Tensor
from rivet.autograd import (
    grad,
    hessian,
    hvp,
    is_grad_enabled,
    jacfwd,
    jacobian,
    jacrev,
    jvp,
    linearize,
    no_grad,
    value_and_grad,
    vjp,
)


def scalar(x):
    return Tensor(x, dtype="float64")


@pytest.mark.parametrize("op", [vjp, jvp, linearize])
def test_auxiliary_tree_is_detached_without_extra_calls(op):
    x, y = scalar(2).require_grad(), scalar(3)
    calls = []

    def f(p, b):
        calls.append(1)
        a = p["a"]
        out = a.square() * b
        return {"z": out, "sum": [a + b]}, {
            "values": [out, a, x],
            "meta": ("train", True),
        }

    args = ({"a": x}, y)
    directions = ({"a": scalar(1)}, scalar(2))
    if op is jvp:
        primal, dy, aux = op(f, args, directions, has_aux=True)
    elif op is linearize:
        primal, push, aux = op(f, *args, has_aux=True)
        dy = push(*directions)
        assert push(*directions)["z"].item() == 20
    else:
        primal, pull, aux = op(f, *args, has_aux=True)
        dp, db = pull({"z": scalar(2), "sum": [scalar(3)]})
        assert dp["a"].item() == 27 and db.item() == 11
        assert pull({"z": scalar(1), "sum": [scalar(0)]})[1].item() == 4
    if op is not vjp:
        assert dy["z"].item() == 20 and dy["sum"][0].item() == 3
    assert (primal["z"].item(), primal["sum"][0].item()) == (12, 5)
    assert calls == [1] and x.grad is None and x.requires_grad
    assert aux["meta"] == ("train", True)
    assert [t.item() for t in aux["values"]] == [12, 2, 2]
    assert all(not t.requires_grad for t in aux["values"])
    assert aux["values"][0].same_storage(primal["z"])


@pytest.mark.parametrize("op", [jacrev, jacfwd, jacobian, hessian])
def test_matrix_aux_and_keyword_parameter_tree(op):
    calls = []

    def model(t, scale=2.0, *, params):
        calls.append(1)
        z = scale * t.square() * params["w"]
        return {"z": z, "parts": (t + params["w"],)}, (z, params)

    # Two scalar outputs. The auxiliary tree contributes no Hessian bytes.
    options = {"max_bytes": 64} if op is hessian else {}
    blocks, (value, saved) = op(model, (2, 0), chunk_size=1, has_aux=True, **options)(
        params={"w": scalar(3), "config": "abc"}, t=scalar(2)
    )
    assert calls == [1] and value.item() == 24 and not value.requires_grad
    assert saved["w"].item() == 3 and not saved["w"].requires_grad
    assert saved["config"] == "abc"
    if op is hessian:
        first, (tw, tt) = blocks["z"]
        ww, wt = first["w"]
        assert first["config"] is None and ww["config"] is None
        assert ww["w"].item() == 0
        assert wt.item() == tw["w"].item() == 8
        assert tt.item() == 12
        assert blocks["parts"][0][1][1].item() == 0
    else:
        dw, dt = blocks["z"]
        assert dw["config"] is None
        assert (dw["w"].item(), dt.item()) == (8, 24)
        assert blocks["parts"][0][1].item() == 1


def test_hvp_aux_single_and_multiple_arguments_preserve_directions():
    x, y = scalar(2), scalar(3)
    calls = []

    def f(a, b):
        calls.append(1)
        return a.square() * b, [a * b]

    (dx, dy), info = hvp(f, (x, y), (y, x), has_aux=True)
    assert (dx.item(), dy.item()) == (26, 12)
    assert info[0].item() == 6 and not info[0].requires_grad
    for args, directions in ((x, y), ((x,), (y,))):
        result, info = hvp(lambda t: f(t, y), args, directions, has_aux=True)
        assert result.item() == 18 and info[0].item() == 6
    assert calls == [1, 1, 1]
    assert grad(lambda d: hvp(lambda t: f(t, y), x, d, has_aux=True)[0])(y).item() == 6


@pytest.mark.parametrize("op", [vjp, jvp, linearize, jacrev, jacfwd, hessian, hvp])
def test_nested_aux_stops_only_diagnostics(op):
    x = scalar(2)

    def outer(t):
        def f(a):
            return a**3, a * t

        if op is vjp:
            _, pull, aux = vjp(f=f, x=t, has_aux=True)
            result = pull(t)
        elif op is jvp:
            _, result, aux = jvp(f, t, t, has_aux=True)
        elif op is linearize:
            _, push, aux = linearize(f, t, has_aux=True)
            result = push(t)
        elif op is hvp:
            result, aux = hvp(f, t, t, has_aux=True)
        else:
            result, aux = op(f, has_aux=True)(t)
        assert not aux.requires_grad and aux.item() == 4
        return result + aux

    expected = {
        vjp: 36,
        jvp: 36,
        linearize: 36,
        jacrev: 12,
        jacfwd: 12,
        hessian: 6,
        hvp: 24,
    }
    assert grad(outer)(x).item() == expected[op]


def test_keyword_slots_keep_declaration_order_across_nested_transforms():
    x, y = scalar(2), scalar(3)
    marker = object()

    def energy(t, coefficient=2.0, *, weight, **kwargs):
        assert kwargs["marker"] is marker
        return coefficient * t.square() * weight

    kwargs = {"weight": y, "marker": marker, "t": x}
    value, (dw, dt) = value_and_grad(energy, (2, 0))(**kwargs)
    assert (value.item(), dw.item(), dt.item()) == (24, 8, 24)
    assert grad(grad(energy, 2), 0)(**kwargs).item() == 8
    assert jacrev(jacfwd(energy, 0), 2)(**kwargs).item() == 8
    assert grad(energy, 2)(x, weight=y, marker=marker).item() == 8
    assert hessian(energy, 0)(**kwargs).item() == 12

    def positional(t, /, *others, bias):
        return (t + sum(others)) * bias

    db, dx = grad(positional, (2, 0))(x, y, bias=y)
    assert (db.item(), dx.item()) == (5, 3)


def test_keyword_validation_precedes_callback_and_keeps_positional_fast_path():
    x = scalar(2.0)

    def invalid(a, spare=None, **kwargs):
        pytest.fail("invalid selection should not call f")

    for op in (grad, value_and_grad, jacrev, jacfwd, hessian):
        with pytest.raises(ValueError):
            op(invalid, 1)(a=x, extra=x)
        with pytest.raises(ValueError):
            op(invalid, 2)(a=x, extra=x)
        with pytest.raises(TypeError):
            op(invalid, True)
        with pytest.raises(ValueError):
            op(invalid, (1, 1))

    class Opaque:
        @property
        def __signature__(self):
            raise AssertionError("positional calls need no signature inspection")

        def __call__(self, t, *, weight):
            return weight * t.square()

    assert grad(Opaque())(x, weight=x).item() == 8
    assert hessian(Opaque())(x, weight=x).item() == 4


@pytest.mark.parametrize("op", [vjp, jvp, linearize, jacrev, jacfwd, hessian, hvp])
def test_aux_validation_and_recovery(op):
    x = scalar(2)

    def invoke(f, flag=True):
        if op in (vjp, linearize):
            return op(f, x, has_aux=flag)
        if op in (jvp, hvp):
            return op(f, x, x, has_aux=flag)
        return op(f, has_aux=flag)(x)

    with pytest.raises(TypeError, match="has_aux"):
        invoke(Tensor.square, 1)
    with pytest.raises(TypeError, match="has_aux"):
        invoke(Tensor.square)
    with pytest.raises(TypeError):
        invoke(lambda t: (t.square(), object()))
    error = LookupError("aux callback")

    def fail(t):
        raise error

    with no_grad(), pytest.raises(LookupError) as caught:
        invoke(fail)
    assert caught.value is error and is_grad_enabled()
    assert invoke(lambda t: (t.square(), None))[-1] is None


def test_per_call_aux_and_empty_parameter_tree():
    class Model:
        def __call__(self, *, t):
            return t.square(), t

    fn = Model()
    ref = weakref.ref(fn)
    transform = jacrev(fn, has_aux=True)

    def evaluate(i, transform=transform):
        g, aux = transform(t=scalar(i))
        return g.item(), aux.item()

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(evaluate, range(12))) == [(2 * i, i) for i in range(12)]
    del fn, transform, evaluate
    gc.collect()
    assert ref() is None
    captured = scalar(5).require_grad()
    (value, aux), result = value_and_grad(lambda *, p: (captured, p), has_aux=True)(
        p=[]
    )
    assert result == [] and aux == [] and value.item() == 5
