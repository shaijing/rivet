"""Every nested transformation executes a verified linear map."""

import math
from itertools import product

import pytest

from rivet import Tensor
from rivet.autograd import grad, jvp, linearize, make_ir


def source(f, x, staged):
    if staged:
        pair = make_ir(f, x).linearize()
        return lambda t: pair(t)[1]
    return lambda t: linearize(f, t)[1].verified()


def contract(handle, reverse, slot):
    return handle.transpose()(slot)[0] if reverse else handle(slot)


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_cube_tracks_point_direction_and_seed(staged, reverse):
    x, w = Tensor(2.0), Tensor(5.0)
    first = source(lambda t: t.square() * t, x, staged)

    def f(t, slot):
        return contract(first(t), reverse, slot)

    # D(3 x² w)[v,dw] = 6 x v w + 3 x² dw.
    for v, dw, expected in [(3.0, 0.0, 180), (0.0, 7.0, 84), (3.0, 7.0, 264)]:
        y, dy = jvp(f, (x, w), (Tensor(v), Tensor(dw)))
        assert y.item() == 60 and dy.item() == expected
    dx, dslot = grad(f, (0, 1))(x, w)
    assert dx.item() == 60 and dslot.item() == 12


def nested(first, x, modes):
    if len(modes) == 1:
        handle = first(x)
    else:
        _, push = linearize(lambda t: nested(first, t, modes[:-1]), x)
        handle = push.verified()
    return contract(handle, modes[-1] == "r", Tensor(1.0))


@pytest.mark.parametrize("staged", [False, True])
def test_quartic_every_forward_reverse_order_through_two_zeros(staged):
    x = Tensor(2.0)
    first = source(lambda t: t.square().square(), x, staged)
    for order, expected in enumerate([32, 48, 48, 24, 0, 0], 1):
        for modes in product("fr", repeat=order):
            assert nested(first, x, modes).item() == expected, modes


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("modes", ["f" * 9, "r" * 9, "rfrfrfrfr"])
def test_exponential_has_a_nonzero_ninth_derivative(staged, modes):
    x = Tensor(0.5)
    first = source(lambda t: t.exp(), x, staged)
    result = nested(first, x, modes)
    assert result.item() == pytest.approx(math.exp(0.5), rel=1e-13)
