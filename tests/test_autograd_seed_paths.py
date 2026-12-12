import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, TensorSpec, jvp, linearize, make_ir, vjp


def test_seed_paths_follow_the_primal_order_and_survive_retries():
    x = Tensor(1.0)
    y = Tensor([2.0, 3.0])
    valid = {"weights": [x, y]}
    wrong = {"weights": [x, x]}

    def identity(t):
        return t

    _, push = linearize(identity, valid)
    _, pull = vjp(identity, valid)
    _, staged = make_ir(identity, valid).linearize()(valid)
    specs = [TensorSpec.of(x), TensorSpec.of(y)]
    assert push.input_specs == push.output_specs == pull.seed_specs == specs
    assert vjp(Tensor.square, x)[1].seed_specs == specs[:1]
    for run in [
        push,
        push.apply_with_stats,
        push.transpose,
        push.verified(),
        staged,
        staged.transpose(),
        pull,
        lambda v: jvp(identity, valid, v),
    ]:
        with pytest.raises(AutogradError) as exc:
            run(wrong)
        assert exc.value.kind == "SeedMismatch"
        assert '["weights"][1]' in exc.value.reason
        assert "expected" in exc.value.reason and "got" in exc.value.reason
        run(valid)
    with pytest.raises(AutogradError) as exc:
        pull.batched({"weights": [y, Tensor([[1.0, 1.0]])]})
    assert '$["weights"][1]' in exc.value.reason
