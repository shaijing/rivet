"""Lifetime, aliasing and simultaneous uses of a checked linear map."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import (
    AutogradError,
    linearize,
    make_ir,
    register_pytree_node,
    unregister_pytree_node,
)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_program_preserves_old_environments_and_releases_last_alias(dtype):
    x = Tensor([2, -3], dtype=dtype)
    z = Tensor([5, 7], dtype=dtype)
    pair = make_ir(lambda t: t.square(), x).linearize()
    _, first = pair(x)
    _, second = pair(z)
    old = first.transpose()
    assert not x.is_uniquely_owned() and not z.is_uniquely_owned()
    alias = first.residuals[0].numpy()
    with pytest.raises(ValueError):
        alias[0] = 17
    with pytest.raises(ValueError):
        alias.flags.writeable = True
    del alias
    seed = Tensor([2, 1], dtype=dtype)
    np.testing.assert_array_equal(first(seed).numpy(), [8, -6])
    np.testing.assert_array_equal(second(seed).numpy(), [20, 14])
    np.testing.assert_array_equal(first.apply_once(seed).numpy(), [8, -6])
    assert not x.is_uniquely_owned()
    np.testing.assert_array_equal(old.apply_once(seed)[0].numpy(), [8, -6])
    assert x.is_uniquely_owned()
    assert not z.is_uniquely_owned()
    del second
    assert z.is_uniquely_owned()
    assert pair(x)[1](seed).numpy().tolist() == [8, -6]


def test_parallel_seeds_repeated_roots_and_retry_use_fresh_slots():
    def duplicate(x):
        y = x.square()
        return y, y

    x = Tensor([2.0, -3.0])
    _, mapping = make_ir(duplicate, x).linearize()(x)
    pull = mapping.transpose()
    with pytest.raises(AutogradError) as err:
        pull.apply((Tensor([1.0, 2.0]), Tensor(1.0)))
    assert err.value.kind == "SeedMismatch"

    def run(i):
        seed = Tensor([i, 2 * i], dtype="float64")
        return pull.apply((seed, seed))[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(-12, 13)))
    # Read only after every call has finished to catch reused output storage.
    for i, result in enumerate(results, -12):
        np.testing.assert_array_equal(result.numpy(), [8 * i, -24 * i])
    np.testing.assert_array_equal(x.numpy(), [2, -3])


class Box:
    def __init__(self, value):
        self.value = value


def test_started_application_outlives_consumption_through_an_alias():
    entered, resume = Event(), Event()
    slow = Box(Tensor(3.0))

    def split(box):
        if box is slow:
            entered.set()
            assert resume.wait(10)
        return (box.value,), None

    register_pytree_node(Box, split, lambda _, items: Box(items[0]))
    try:
        point = Box(Tensor(2.0))
        _, handle = make_ir(lambda b: b.value.square(), point).linearize()(point)
        alias = handle
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(handle.apply, slow)
            try:
                assert entered.wait(10)
                assert alias.apply_once(Box(Tensor(-1.0))).item() == -4
                with pytest.raises(AutogradError) as err:
                    handle.apply(point)
                assert err.value.kind == "Consumed"
            finally:
                resume.set()
            assert pending.result().item() == 12
    finally:
        unregister_pytree_node(Box)


def test_output_callback_exception_and_codec_cycle_release_residuals():
    class Codec:
        fail = False

        def join(self, _, items):
            if self.fail:
                raise LookupError("output reconstruction")
            return Box(items[0])

    codec = Codec()
    ref = weakref.ref(codec)
    x = Tensor(3.0)
    register_pytree_node(Box, lambda b: ((b.value,), None), codec.join)
    try:
        codec.pair = make_ir(lambda t: Box(t.square()), x).linearize()
        _, codec.handle = codec.pair(x)
        codec.fail = True
        with pytest.raises(LookupError, match="output reconstruction"):
            codec.handle.apply(Tensor(1.0))
        codec.fail = False
        assert codec.handle(Tensor(-2.0)).value.item() == -12
    finally:
        unregister_pytree_node(Box)
    assert not x.is_uniquely_owned()
    del codec
    gc.collect()
    assert ref() is None
    assert x.is_uniquely_owned()


def test_deep_tape_is_released_before_the_last_frozen_handle():
    def chain(a):
        y = a.square()
        for _ in range(10_000):
            y = y + a
        return y

    x = Tensor(2.0)
    _, push = linearize(chain, x)
    reverse = push.verified().transpose()
    del push
    assert not x.is_uniquely_owned()
    assert reverse.apply_once(Tensor(1.0))[0].item() == 10_004
    assert x.is_uniquely_owned()
