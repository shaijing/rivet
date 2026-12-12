"""Logical lane signatures and tree-shaped batch axes on staged programs."""

import numpy as np
import pytest

from rivet import Tensor
from rivet.autograd import TensorSpec, make_ir, vmap


@pytest.mark.parametrize("batch", [0, 1, 4])
def test_lane_shapes_round_trip_shared_and_nonleading_batch_axes(batch):
    specs = [TensorSpec((2, batch, 3)), TensorSpec((3, batch)), TensorSpec(())]
    axes = [1, -1, None]
    n, lanes = TensorSpec.vmap_lanes(specs, axes)
    assert n == batch and lanes == [
        TensorSpec((2, 3)),
        TensorSpec((3,)),
        TensorSpec(()),
    ]
    lane = make_ir(lambda a, b, c: (a * b + c).sum(0), *lanes)
    mapped = lane.vmap(n, axes, -1)
    assert mapped.input_specs == tuple(specs)
    a = np.arange(6 * n, dtype="float64").reshape(2, n, 3)
    b = np.arange(3 * n, dtype="float64").reshape(3, n)
    y = mapped(Tensor.from_numpy(a), Tensor.from_numpy(b), Tensor(2.0))
    np.testing.assert_array_equal(y.numpy(), (a * b.T + 2).sum(0).T)


def test_validation_precedes_the_lane_callback_and_shared_axes_have_no_size():
    a = TensorSpec((3, 2))
    b = TensorSpec((2, 4))
    with pytest.raises(ValueError, match="same length"):
        TensorSpec.vmap_lanes([a, b], [0, -1])
    with pytest.raises(ValueError, match="mapped input"):
        TensorSpec.vmap_lanes([a], None)
    with pytest.raises(ValueError, match="dimension"):
        TensorSpec.vmap_lanes([a], -3)
    with pytest.raises(ValueError, match="axis per value"):
        TensorSpec.vmap_lanes([a, b], [])
    calls = []

    def f(x, y):
        calls.append(1)
        return x + y

    with pytest.raises(ValueError, match="same length"):
        vmap(f, (0, -1), strategy="program")(Tensor.zeros((3, 2)), Tensor.zeros((2, 4)))
    assert not calls


@pytest.mark.parametrize("outer,inner", [(0, 3), (2, 0), (1, 1), (3, 5)])
@pytest.mark.parametrize("shared_vector", [True, False])
def test_nested_index_maps_keep_repeated_scatter_destinations_in_each_lane(
    outer, inner, shared_vector
):
    ids = (
        Tensor([2, 2, 0], dtype="int64")
        if shared_vector
        else Tensor([[2, 2, 0], [1, 3, 1]], dtype="int64")
    )
    calls = []

    def lane(item):
        calls.append(1)
        x, base = item["x"], item["base"]
        if shared_vector:
            read = x.index_select(ids, 1)
            result = base.index_add(ids, read, 1)
        else:
            read = x.gather(ids, 1)
            result = base.scatter_add(ids, read, 1)
        return {"values": [read, result], "shared": base, "mode": item["mode"]}

    spec = TensorSpec((2, 4))
    p = make_ir(lane, {"x": spec, "base": spec, "mode": "fixed"})
    first = p.vmap(
        inner,
        ({"mode": None, "base": None, "x": -1},),
        {"shared": None, "values": [1, -1], "mode": None},
    )
    mapped = first.vmap(
        outer,
        ({"x": 1, "base": None, "mode": None},),
        {"values": [-1, 1], "shared": None, "mode": None},
    )
    data = np.arange(8 * outer * inner, dtype="float64").reshape(2, outer, 4, inner)
    base = np.arange(8, dtype="float64").reshape(2, 4)
    item = {
        "mode": "fixed",
        "base": Tensor.from_numpy(base),
        "x": Tensor.from_numpy(data),
    }
    result = mapped(item)
    assert calls == [1]
    assert result["mode"] == "fixed"
    np.testing.assert_array_equal(result["shared"].numpy(), base)
    expected = np.empty((2, inner, 3, outer))
    accumulated = np.empty_like(data)
    for i in range(outer):
        for j in range(inner):
            sample = lane({**item, "x": Tensor.from_numpy(data[:, i, :, j].copy())})
            read, added = sample["values"]
            expected[:, j, :, i] = read.numpy()
            accumulated[:, i, :, j] = added.numpy()
    read, added = result["values"]
    np.testing.assert_array_equal(read.numpy(), expected)
    np.testing.assert_array_equal(added.numpy(), accumulated)


def test_tree_validation_and_flat_program_axis_compatibility():
    spec = TensorSpec((2,))
    p = make_ir(lambda d: {"y": d["a"] + d["b"], "b": d["b"]}, {"a": spec, "b": spec})
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = Tensor([7.0, 8.0])
    for mapped in (
        p.vmap(3, (-1, None), (-1, None)),
        p.vmap(3, ({"a": -1, "b": None},), {"b": None, "y": -1}),
    ):
        out = mapped({"b": b, "a": a})
        np.testing.assert_array_equal(out["y"].numpy(), a.numpy() + b.numpy()[:, None])
    with pytest.raises(ValueError, match="in_axes"):
        p.vmap(3, ({"a": 0, "bad": None},))
    with pytest.raises(ValueError, match="out_axes"):
        p.vmap(3, 0, {"bad": None, "y": 0})
    with pytest.raises(ValueError, match="unmapped"):
        p.vmap(3, 0, {"b": None, "y": 0})
    with pytest.raises(TypeError):
        p.vmap(3, True)


@pytest.mark.parametrize("size", [0, 1, 5])
def test_gradient_of_mapped_prefix_gather_sums_the_shared_gradient(size):
    ids = Tensor([[1, 1, 0]], dtype="int64")
    lane = make_ir(
        lambda x, b: (x.gather(ids, 1) + b).sum(),
        TensorSpec((2, 4)),
        TensorSpec((3,)),
    )
    args = (
        Tensor.ones((2, size, 4), dtype="float64"),
        Tensor.ones((3,), dtype="float64"),
    )
    mapped = lane.vmap(size, (1, None))
    total = make_ir(lambda x, b: mapped(x, b).sum(), *args)
    dx, db = total.grad()(*args)
    each_x, each_b = lane.grad().vmap(size, (1, None), (1, 0))(*args)
    expected = np.zeros((2, size, 4))
    expected[0, :, :2] = [1, 2]
    np.testing.assert_array_equal(dx.numpy(), expected)
    np.testing.assert_array_equal(each_x.numpy(), expected)
    np.testing.assert_array_equal(db.numpy(), np.full(3, size))
    np.testing.assert_array_equal(each_b.numpy().sum(0), db.numpy())


def test_direct_program_default_maps_tensor_leaves_and_preserves_static_metadata():
    p = make_ir(
        lambda d: (d["x"].square(), d["tag"]), {"x": TensorSpec((2,)), "tag": "v1"}
    )
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    y, tag = p.vmap(2)({"x": x, "tag": "v1"})
    np.testing.assert_array_equal(y.numpy(), x.numpy() ** 2)
    assert tag == "v1"
