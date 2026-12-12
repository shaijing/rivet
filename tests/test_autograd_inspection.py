"""Graph descriptions retain metadata only and preserve parallel edges."""

import gc
import json
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

from rivet import Tensor
from rivet.autograd import AutogradError, Graph, GraphNode, detect_anomaly, grad, graph


def test_shared_roots_and_repeated_edges_survive_serialization():
    x = Tensor.ones((4, 3), dtype="float64").require_grad()
    view = x[:1]
    y = view * view
    z = (y + Tensor.ones((1, 3), dtype="float64")).sum()
    description = graph((y, z, y))
    assert isinstance(description, Graph)
    a, b, c = description.roots
    assert a == c and a != b
    nodes = {n.id: n for n in description.nodes}
    mul = nodes[a]
    assert isinstance(mul, GraphNode)
    assert mul.shape == (1, 3) and mul.dtype == "float64"
    assert mul.op == "mul" and len(mul.inputs) == 2 and mul.inputs[0] == mul.inputs[1]
    assert mul.snapshot_bytes == 4 * 3 * 8
    assert nodes[b].op == "sum_all" and nodes[b].shape == ()
    assert nodes[nodes[b].inputs[0]].inputs == (a, None)
    assert x.grad is None
    data = json.loads(description.to_json())
    assert data["roots"] == [a, b, a]
    assert len(data["nodes"]) == len(nodes)
    for row in data["nodes"]:
        assert tuple(row["inputs"]) == nodes[row["id"]].inputs
    dot = description.to_dot()
    assert dot.count(f"n{mul.inputs[0]} -> n{a} ") == 2
    assert dot.count(f"n{a} -> out") == 2
    with pytest.raises(AttributeError):
        mul.op = "changed"
    with pytest.raises(AttributeError):
        description.roots = ()
    z.backward()
    assert graph((y, z, y)).to_json() == description.to_json()


def test_nested_annotations_and_untracked_rejection():
    x = Tensor(0.25)
    with pytest.raises(AutogradError) as exc:
        x.graph()
    assert exc.value.kind == "NoGraph"
    with pytest.raises(ValueError):
        graph([])
    captured = []

    def outer(t):
        def inner(a):
            y = a.sin() * t
            captured.append(y.graph())
            return y

        return grad(inner)(t)

    grad(outer)(x)
    report = captured[0]
    by_id = {node.id: node for node in report.nodes}
    child = by_id[report.roots[0]]
    assert child.layer != 0 and child.parent_layer != 0
    assert by_id[child.outer].layer == child.parent_layer
    assert "projection" in report.to_dot()
    with detect_anomaly():
        t = x.require_grad()
        y = (t.expm1() + t.square()).sum()
    assert all(
        n.shape == () and n.dtype == t.dtype for n in y.graph().nodes if n.op != "leaf"
    )


def test_snapshot_does_not_retain_hook_or_graph():
    class Listener:
        def __call__(self, gradient):
            return gradient

    listener = Listener()
    weak = weakref.ref(listener)
    x = Tensor(2.0).require_grad()
    x.register_hook(listener)
    del listener
    y = x.square()
    report = y.graph()
    assert weak() is not None
    del x, y
    gc.collect()
    assert weak() is None
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(set(pool.map(lambda _: report.to_json(), range(20)))) == 1
