import numpy as np

from rivet import Generator, Tensor


def test_named_math_families_and_exact_scalars():
    families = {"elementwise", "numerics", "reductions"}
    expected = {op for op, family, _ in Tensor.op_definitions() if family in families}
    assert {"sum_dims", "min_dims", "max_dims", "leaky_relu", "eq_scalar"} <= expected
    n = (1 << 54) + 1
    x = Tensor.ones((2,), dtype="int64")
    y = x.add_scalar(n)
    np.testing.assert_array_equal(y.numpy(), [n + 1, n + 1])
    np.testing.assert_array_equal(y.clamp(0, n).numpy(), [n, n])


def test_named_strided_stats_and_numeric_parameters():
    x = Tensor.arange(6, dtype="float32").reshape((2, 3)).transpose(0, 1)
    y = x.affine(mul=2, add=-4)
    z = y.leaky_relu(negative_slope=0.25)
    expected = x.numpy() * 2 - 4
    np.testing.assert_array_equal(
        z.numpy(), np.where(expected < 0, expected * 0.25, expected)
    )
    var, mean = x.var_mean(dim=-1, correction=0, keepdim=True)
    np.testing.assert_allclose(var.numpy(), x.numpy().var(axis=-1, keepdims=True))
    np.testing.assert_allclose(mean.numpy(), x.numpy().mean(axis=-1, keepdims=True))


def test_shared_views_and_mixed_advanced_indices():
    x = Tensor.arange(6, dtype="int64").reshape((2, 3))
    views = x.iter_dim(-1)
    assert iter(views) is views
    parts = list(views)
    assert len(parts) == 3 and all(part.same_storage(x) for part in parts)
    indices = Tensor([2, 0], dtype="int64")
    y = x[:, indices]
    assert Tensor.infer("advanced_index", [x.spec()], indices=(slice(None), indices))[
        "tensors"
    ] == [y.spec()]
    np.testing.assert_array_equal(y.numpy(), [[2, 0], [5, 3]])
    left, right = x.split_with_sizes([1, 2], dim=-1)
    assert left.same_storage(x) and right.same_storage(x)


def test_registered_typed_methods_preserve_values_and_broadcast_axes():
    x = Tensor.arange(3, dtype="float32")
    y = Tensor.ones((2, 3))
    assert x.cross(y, dim=-1).shape == (2, 3)
    assert x.cosine_similarity(y, dim=-1).shape == (2,)
    n = 2**63 - 1
    labels = Tensor([0, 1], dtype="int64")
    encoded = labels.one_hot_fill(
        num_classes=2, on_value=n, off_value=-1, dtype="int64"
    )
    assert encoded.numpy().tolist() == [[n, -1], [-1, n]]
    padded, lengths = Tensor.pad_sequence(
        [labels, labels[:1]], padding_side="left", padding_value=n, return_lengths=True
    )
    assert padded.numpy().tolist() == [[0, 1], [n, 0]]
    assert lengths.numpy().tolist() == [2, 1]
    assert Tensor.copy_many_to([], device="cpu") == []


def test_multinomial_uses_the_supplied_stream():
    weights = Tensor.ones((3, 5))
    a, b = Generator(23), Generator(23)
    for replacement in (False, True):
        kwargs = {"samples": 3, "replacement": replacement, "rng": a}
        predicted = Tensor.infer("multinomial", [weights], **kwargs)
        assert a.state == b.state
        actual = weights.multinomial(3, replacement=replacement, generator=a)
        expected = weights.multinomial(3, replacement=replacement, generator=b)
        assert predicted["tensors"] == [actual.spec()]
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
        assert a.state == b.state
