"""Check stable ordering and deterministic overwrite semantics across XLA targets."""

import numpy as np
import pytest

import rivet as rv


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires a PJRT CUDA device")
    return request.param


def check_graph(device, f, inputs, expected, ops):
    ir = rv.make_ir(f, inputs)
    for target in ("cpu", "cuda", "portable"):
        text = ir.stablehlo_ir(target=target)
        assert "custom_call" not in text
        for op in ops:
            assert f"stablehlo.{op}" in text
    client = rv.XlaClient.cpu() if device == "cpu" else rv.XlaClient.cuda(0)
    args = [x.to_device(device) for x in inputs]
    for outputs in (
        f(*args),
        rv.jit(f)(*args),
        client.compile_stablehlo(text)(*inputs),
    ):
        for out, ref in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(out.cpu().numpy(), ref)


def test_indexed_updates(device):
    def f(base, ids, data):
        return (
            base.scatter(ids, data, 1),
            base.scatter_add(ids, data, 1),
            base.gather(ids, 1),
        )

    check_graph(
        device,
        f,
        [
            rv.Tensor([[1, 2, 3], [4, 5, 6]]),
            rv.Tensor([[2, 1, 2], [0, 0, 0]], dtype="int32"),
            rv.Tensor([[5, 7, 9], [3, 6, 9]]),
        ],
        [[[1, 7, 9], [9, 5, 6]], [[1, 9, 17], [22, 5, 6]], [[3, 2, 3], [4, 4, 4]]],
        ["gather", "scatter"],
    )


def test_stable_selection(device):
    def f(x):
        return (
            x.argsort(-1, True),
            *x.topk_with_indices(3, sorted=False),
            *x.median_with_indices(),
            x.quantile(0.25),
        )

    check_graph(
        device,
        f,
        [
            rv.Tensor(
                [[0.0, -0.0, 2.0, 2.0], [np.nan, 1.0, 2.0, np.nan]], dtype="float64"
            )
        ],
        [
            [[2, 3, 0, 1], [2, 1, 0, 3]],
            [[0.0, 2.0, 2.0], [np.nan, 1.0, 2.0]],
            [[0, 2, 3], [0, 1, 2]],
            [0.0, np.nan],
            [1, 0],
            [0.0, np.nan],
        ],
        ["sort"],
    )


def test_bad_index_does_not_poison_jit(device):
    x = rv.Tensor([2.0, 3.0], device=device)
    f = rv.jit(lambda a, i: a.index_select(i, 0))
    for bad in (-1, 2):
        i = rv.Tensor([bad], dtype="int64", device=device)
        with pytest.raises(RuntimeError, match="index"):
            x.index_select(i, 0)
        with pytest.raises(RuntimeError, match="index"):
            f(x, i)
    np.testing.assert_array_equal(f(x, i.ones_like()).cpu().numpy(), [3.0])


def test_selection_transforms(device):
    x = rv.Tensor([1.0, 4.0, 3.0], device=device)
    tangent = rv.Tensor([1.0, 2.0, -1.0], device=device)
    ids = rv.Tensor([2, 0, 1], dtype="int32", device=device)

    def select(t):
        return t.index_select(ids, 0).topk(2).sum()

    for f in (select, rv.jit(select)):
        value, first = rv.jvp(f, x, tangent)
        assert value.cpu().item() == 7.0
        assert first.cpu().item() == 1.0
        grad = rv.vjp(f, x)[1](value.ones_like())
        np.testing.assert_array_equal(grad.cpu().numpy(), [0.0, 1.0, 1.0])
        first, second = rv.jet(f, x, [tangent, None])[1]
        assert first.cpu().item() == 1.0
        assert second.cpu().item() == 0.0
