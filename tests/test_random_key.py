"""Immutable keys and eager vmap replay the corresponding Generator streams."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Generator, RandomKey, Tensor
from rivet.autograd import checkpoint, vjp, vmap


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_children_replay_generator_and_are_thread_safe(dtype):
    seed = 2**64 - 1
    key = RandomKey(seed)
    children = key.split()
    assert children == key.split(4)[:2]
    assert len(set(children)) == 2 and key.split(0) == []
    with pytest.raises(AttributeError):
        key.state = 42
    with pytest.raises(OverflowError):
        key.split(-1)
    with pytest.raises(ValueError):
        key.split(2**64 - 1)

    def sample(child):
        return (
            child.uniform((3, 4), dtype=dtype).numpy(),
            child.normal((3, 4), dtype=dtype).numpy(),
        )

    with ThreadPoolExecutor(4) as pool:
        for index, results in enumerate(pool.map(sample, children * 4)):
            i = index % 2
            child = children[i]
            assert child == key.fold_in(i) == RandomKey(child.state)
            assert child.state == Generator(seed).fork(i).state
            for actual, draw in zip(results, (Tensor.rand, Tensor.randn), strict=True):
                reference = draw((3, 4), dtype=dtype, generator=Generator(seed).fork(i))
                np.testing.assert_array_equal(actual, reference.numpy(), strict=True)
    assert key.state == seed


@pytest.mark.parametrize("outer", ["same", "different"])
@pytest.mark.parametrize("inner", ["same", "different"])
def test_nested_eager_lanes_and_checkpoint(outer, inner):
    key = RandomKey(725)
    x = Tensor.ones((2, 3, 4), dtype="float64")

    def noise(t):
        return t * key.normal(t.shape, dtype=t.dtype)

    with pytest.raises(ValueError, match="random"):
        vmap(noise)(x)
    row = vmap(lambda t: checkpoint(noise, t), randomness=inner)
    mapped = vmap(row, randomness=outer)
    result, pull = vjp(mapped, x)
    expected = np.empty(x.shape)
    for i in range(2):
        parent = key if outer == "same" else key.fold_in(i)
        for j in range(3):
            child = parent if inner == "same" else parent.fold_in(j)
            expected[i, j] = child.normal((4,), dtype="float64").numpy()
    for value in (result, pull(x), pull(x), mapped(x)):
        np.testing.assert_array_equal(value.numpy(), expected)
    assert mapped(Tensor.ones((0, 3, 4), dtype=x.dtype)).shape == (0, 3, 4)
    assert key.state == 725
