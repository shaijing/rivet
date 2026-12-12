"""No parameter leaves and no output leaves are distinct from empty axes."""

import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    grad,
    hessian,
    hvp,
    jacfwd,
    jacrev,
    jvp,
    linearize,
    linearize_symbolic,
    value_and_grad,
    vjp,
)


@pytest.mark.parametrize("empty", [[], {}, {"a": [(), {}]}])
def test_empty_parameter_gradient_and_output_structure(empty):
    x = Tensor(2.0).require_grad()
    assert grad(lambda _: x)(empty) == empty
    (value, aux), g = value_and_grad(lambda p: (x, {"x": x, "p": p}), has_aux=True)(
        empty
    )
    assert g == empty and aux["p"] == empty
    assert not value.requires_grad and not aux["x"].requires_grad
    assert grad(lambda t: value_and_grad(lambda p: t.square())(empty)[0])(x).item() == 4
    for transform in (jacfwd, jacrev, hessian):
        assert transform(lambda _: x)(empty) == empty
        assert transform(lambda t: empty)(x) == empty
    assert hvp(lambda _: x, empty, empty) == empty
    assert jvp(lambda _: x, empty, empty)[1].item() == 0
    assert jvp(lambda _: empty, x, x)[1] == empty
    _, pull = vjp(lambda p: x, empty)
    assert pull(x) == empty
    _, lin = linearize(lambda t: empty, x)
    assert lin(x) == empty
    assert lin.transpose(empty)[0].item() == 0
    _, symbolic = linearize_symbolic(lambda p: empty, empty)
    assert symbolic(empty) == empty
    assert symbolic.transpose(empty) == (empty,)
    with pytest.raises(AutogradError) as caught:
        grad(lambda _: Tensor.ones((2,)))(empty)
    assert caught.value.kind == "SeedMismatch"
    assert x.grad is None
