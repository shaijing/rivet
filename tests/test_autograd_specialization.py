from rivet import RandomKey, Tensor
from rivet.autograd import PrimitiveRegistry, TensorSpec, jit, make_ir


def test_rule_version_and_key_select_a_specialization_without_dynamic_owners():
    registry = PrimitiveRegistry()
    spec = TensorSpec((), dtype="float64")
    first = registry.register("loss", 1, make_ir(lambda x: x.square(), spec))
    calls = []

    @jit(static_argnums=(1, 2))
    def evaluate(x, op, key):
        calls.append((op.version, key.state))
        return registry.resolve(op)(x) * x.random_uniform(key)

    x = Tensor(3.0)
    stream = RandomKey(44)
    child = stream.fold_in(1)
    scale = stream.uniform((), dtype=x.dtype).item()
    assert evaluate(x, first, stream).item() == 9 * scale
    second = registry.register("loss", 2, make_ir(lambda x: -x, spec))
    assert evaluate(x, second, stream).item() == -3 * scale
    assert (
        evaluate(x, second, child).item()
        == -3 * child.uniform((), dtype=x.dtype).item()
    )
    assert evaluate(Tensor(4.0), first, RandomKey(44)).item() == 16 * scale
    assert calls == [(1, 44), (2, 44), (2, child.state)]
    assert x.is_uniquely_owned()
    assert evaluate.cache_size == 3
