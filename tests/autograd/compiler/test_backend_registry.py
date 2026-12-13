"""Executable caching must preserve signatures, placement and derivative rules."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import BackendRegistry, DonationBuffer, cond, make_ir


def scalar(value):
    return Tensor(value, dtype="float64")


def square():
    return make_ir(lambda x: x * x, scalar(1)).freeze()


class Compiler:
    def __init__(self):
        self.calls = 0

    def check(self, program, device):
        assert device is None

    def compile(self, program, device):
        self.calls += 1
        time.sleep(0.01)
        return program.compile()


def test_concurrent_cache_reuses_code_but_rebinds_trees():
    registry = BackendRegistry(2)
    compiler = Compiler()
    registry.register("host", compiler, 3)
    with pytest.raises(ValueError, match="duplicate"):
        registry.register("host", compiler, 4)
    a = square()
    b = make_ir(lambda x: {"value": x * x}, scalar(2)).freeze()
    assert a.fingerprint == b.fingerprint
    assert "rivet.mul" in a.pliron_ir()

    def run(i):
        f = registry.compile("host", a if i % 2 == 0 else b)
        y = f(scalar(i))
        return (y if i % 2 == 0 else y["value"]).item()

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(run, range(16))) == [i * i for i in range(16)]
    assert compiler.calls == registry.cache_size == 1
    held = registry.compile("host", a)
    registry.clear_cache()
    assert registry.cache_size == 0 and held(scalar(5)).item() == 25
    assert run(2) == 4 and compiler.calls == 2


def test_keys_and_eviction():
    def offset(value):
        c = scalar(value)
        return make_ir(lambda x: x + c, scalar(1)).freeze()

    registry = BackendRegistry(1)
    registry.register_alias("local", "native")
    p, q = offset(1), offset(2)
    assert p.fingerprint == offset(1).fingerprint != q.fingerprint
    assert registry.compile("local", p)(scalar(3)).item() == 4
    assert registry.compile("local", q)(scalar(3)).item() == 5
    assert registry.cache_size == 1
    assert registry.compile("interpreter", p)(scalar(3)).item() == 4
    assert registry.cache_size == 1
    disabled = BackendRegistry(0)
    disabled.compile("interpreter", p)
    assert disabled.cache_size == 0


def test_explicit_capability_failure_retry_and_recursion():
    p = make_ir(
        lambda x: cond(x, lambda a: a.sin(), lambda a: a.cos(), x), scalar(1)
    ).freeze()
    registry = BackendRegistry()
    report = registry.capabilities(p)
    assert report["interpreter"] is None
    assert "cond" in report["native"]
    for fn in (registry.check, registry.compile):
        with pytest.raises(ValueError, match="cond"):
            fn("native", p)
    assert registry.cache_size == 0
    assert registry.compile("interpreter", p)(scalar(0)).item() == 1

    class Retry(Compiler):
        def compile(self, program, device):
            self.calls += 1
            if self.calls == 1:
                return registry.compile("retry", program)
            return program

    registry.register("retry", Retry(), 1)
    with pytest.raises(ValueError, match="recursive"):
        registry.compile("retry", p)
    assert registry.compile("retry", p)(scalar(0)).item() == 1


def test_compile_frozen_gradient_and_donation():
    x = Tensor([1, 2, 3], dtype="float64")
    p = make_ir(lambda t: (t.square() + t.square().sin()).sum(), x)
    registry = BackendRegistry()
    grad = registry.compile("native", p.grad().freeze(cse=True))
    expected = 2 * x.numpy() * (1 + np.cos(x.numpy() ** 2))
    np.testing.assert_allclose(grad(x)[0].numpy(), expected)
    pair = p.linearize_ir()
    _, r = pair.primal.compile()(x)
    np.testing.assert_allclose(
        pair.transposed.compile()(r, scalar(1))[0].numpy(), expected
    )
    offer = DonationBuffer(scalar(3))
    native = registry.compile("native", square())
    y, reused = native.run_donated(offer)
    assert reused and offer.consumed and y.item() == 9
    with pytest.raises((ValueError, RuntimeError)):
        native.run_donated(offer)


def test_cse_sources_remain_diagnostic_and_share_native_code():
    def redundant(x):
        x.square()
        return x.square().sin()

    x = scalar(1)
    a = make_ir(lambda x: x.square().sin(), x).freeze(cse=True)
    b = make_ir(redundant, x).freeze(cse=True)
    assert a.source_indices == [0, 1]
    assert b.source_indices == [0, 2]
    assert a.fingerprint == b.fingerprint
    registry = BackendRegistry()
    for program in (a, b):
        result = registry.compile("native", program)(scalar(2))
        assert result.item() == pytest.approx(np.sin(4))
    assert registry.cache_size == 1


def test_semantic_keys_preserve_dependencies_and_repeated_return_order():
    x = scalar(1)
    registry = BackendRegistry()
    programs = [
        make_ir(fn, x, x).freeze()
        for fn in (
            lambda a, b: (a - b, a, a),
            lambda a, b: (b - a, a, a),
            lambda a, b: (a, a - b, a),
            lambda a, b: (a - b, a, b),
        )
    ]
    assert len({p.fingerprint for p in programs}) == len(programs)
    for p in programs:
        registry.compile("interpreter", p)
    assert registry.cache_size == len(programs)
