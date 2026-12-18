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


def test_named_and_dynamic_calls_share_logical_boundaries():
    x = Tensor.ones((3, 2))
    result, calls = Primitive.record(
        lambda: Primitive("square").bind([x.mul(x).transpose(0, 1)])
    )
    assert calls == ["mul", "transpose", "square"]
    assert result.shape == (2, 3)
    _, calls = Primitive.record(lambda: Tensor.apply("square", [x]))
    assert calls == ["square"]


def test_random_and_exclusive_bindings():
    a, b, c = Generator(13), Generator(13), Generator(13)
    rand = Primitive("rand")
    for _ in range(2):
        draw, calls = Primitive.record(
            lambda: rand.bind([], shape=(3,), dtype="float32", rng=a)
        )
        assert calls == ["rand"]
        expected = Tensor.apply("rand", [], shape=(3,), dtype="float32", rng=b)
        np.testing.assert_array_equal(draw.numpy(), expected.numpy())
        named = Tensor.rand((3,), dtype="float32", generator=c)
        np.testing.assert_array_equal(draw.numpy(), named.numpy())
    dest = ExclusiveTensor(Tensor.ones((3,)))
    peer = ExclusiveTensor(Tensor.zeros((3,)))
    _, calls = Primitive.record(lambda: Primitive("swap").bind_exclusive(dest, peer))
    assert calls == ["swap"]
    assert dest.into_tensor().numpy().tolist() == [0, 0, 0]
    assert peer.into_tensor().numpy().tolist() == [1, 1, 1]


def test_bind_nested_error_restores_outer_transform():
    x = Tensor.ones((2, 3))

    def run():
        with pytest.raises(ValueError, match="invalid dimension"):
            Primitive("transpose").bind([x], dim1=0, dim2=3)
        _, inner = Primitive.record(lambda: x.mul(x))
        assert inner == ["mul"]
        return x.square()

    result, calls = Primitive.record(run)
    assert calls == ["transpose", "square"]
    np.testing.assert_array_equal(result.numpy(), x.numpy())
