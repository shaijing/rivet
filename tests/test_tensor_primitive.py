import numpy as np
import pytest

from rivet import ExclusiveTensor, Generator, Primitive, Tensor


def test_static_primitive_lookup_and_rules():
    for name in Tensor.op_names():
        op = Primitive(name)
        assert op.name == name
        assert op.schema == Tensor.op_schema(name)
    assert Primitive("astype").name == "cast"
    exp = Primitive("exp")
    x = Tensor.ones((3, 2))
    assert exp.infer([x]) == exp.abstract_eval([x]) == Tensor.infer("exp", [x])
    integers = [((2,), "int32")]
    assert exp.abstract_eval(integers)["tensors"][0]["shape"] == (2,)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        exp.infer(integers)


def test_execution_is_only_exposed_through_named_methods():
    for cls in (Tensor, ExclusiveTensor):
        assert not hasattr(cls, "apply")
        assert not hasattr(cls, "apply_ops")
    for name in ("bind", "bind_exclusive", "bind_with_rng", "record"):
        assert not hasattr(Primitive, name)
    x = Tensor.ones((3, 2))
    result = x.mul(x).transpose(0, 1).square()
    assert result.shape == (2, 3)


def test_named_random_and_exclusive_operations():
    a, b = Generator(13), Generator(13)
    for _ in range(2):
        draw = Tensor.rand((3,), generator=a)
        np.testing.assert_array_equal(
            draw.numpy(), Tensor.rand((3,), generator=b).numpy()
        )
    dest = ExclusiveTensor(Tensor.ones((3,)))
    peer = ExclusiveTensor(Tensor.zeros((3,)))
    dest.swap(peer)
    assert dest.into_tensor().numpy().tolist() == [0, 0, 0]
    assert peer.into_tensor().numpy().tolist() == [1, 1, 1]
