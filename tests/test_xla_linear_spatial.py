"""Portable matrix, contraction and image arithmetic, including derivatives."""

import numpy as np
import pytest

import rivet as rv


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires CUDA PJRT")
    return request.param


def test_solve_pivoting_and_singular_recovery(device):
    rng = np.random.default_rng(716)
    a = rng.normal(size=(7, 7))
    b = rng.normal(size=(7, 3))
    x, y = [rv.Tensor.from_numpy(z).to_device(device) for z in (a, b)]

    def factors(t, rhs):
        return t.solve(rhs), t.inv(), t.det()

    text = rv.make_ir(factors, [x, y]).stablehlo_ir()
    assert "custom_call" not in text
    client = rv.XlaClient.cpu() if device == "cpu" else rv.XlaClient.cuda(0)
    graph = client.compile_stablehlo(text)
    compiled = rv.jit(factors)
    with pytest.raises(RuntimeError, match="zero pivot"):
        compiled(x.zeros_like(), y)
    for result in (factors(x, y), compiled(x, y), graph(x.cpu(), y.cpu())):
        for z, ref in zip(
            result,
            [np.linalg.solve(a, b), np.linalg.inv(a), np.linalg.det(a)],
            strict=True,
        ):
            np.testing.assert_allclose(z.cpu().numpy(), ref, atol=1e-11)


@pytest.mark.parametrize("op", ["solve", "det", "einsum", "spatial", "rank", "gram"])
def test_linear_spatial_derivatives(op, device):
    x = rv.Tensor([[3.0, 1.0], [1.0, 2.0]], dtype="float64", device=device)
    rhs = rv.Tensor([4.0, 3.0], dtype="float64", device=device)

    def loss(t):
        if op == "solve":
            return t.solve(rhs).sum()
        if op == "det":
            return t.det()
        if op == "einsum":
            return rv.Tensor.einsum("ij,ij->", [t, t])
        if op == "rank":
            return rv.linalg.symmetric_rank1_update(t.zeros_like(), t.sum(1)).sum()
        if op == "gram":
            return rv.linalg.gram_update(t.zeros_like(), t).sum()
        image = t.reshape((1, 2, 2))
        return image.interpolate2d((3, 3), mode="bilinear").adaptive_avg_pool2d(1).sum()

    # Directional derivatives along x use the homogeneity of each expression.
    degree = {"solve": -1, "det": 2, "einsum": 2, "spatial": 1, "rank": 2, "gram": 2}[
        op
    ]
    expected = {
        "solve": 2,
        "det": 5,
        "einsum": 15,
        "spatial": 1.75,
        "rank": 49,
        "gram": 25,
    }[op]
    for f in (loss, rv.jit(loss)):
        primal, tangent = rv.jvp(f, x, x)
        np.testing.assert_allclose(primal.cpu().item(), expected)
        np.testing.assert_allclose(tangent.cpu().item(), degree * expected)
        grad = rv.vjp(f, x)[1](primal.ones_like())
        np.testing.assert_allclose((grad * x).sum().cpu().item(), degree * expected)
        _, terms = rv.jet(f, x, [x, None])
        np.testing.assert_allclose(
            terms[1].cpu().item(), degree * (degree - 1) * expected, atol=1e-12
        )


def test_padded_fold_layout_and_grid_reflection(device):
    # Column channel 0 contributes ones and channel 1 contributes twos.
    columns = np.repeat([1.0, 2.0], 36).reshape(1, 18, 4)
    grid = np.array([[[[-1.0, 1.0], [0.0, 0.0], [3.5, -4.5]]]])
    x, g = [rv.Tensor.from_numpy(a).to_device(device) for a in (columns, grid)]

    def sample(t, coords):
        image = t.fold2d(2, 3, padding=1, layout="nhwc")
        return image.grid_sample_2d(coords, layout="nhwc", padding_mode="reflection")

    for f in (sample, rv.jit(sample)):
        result = f(x, g)
        np.testing.assert_allclose(result.cpu().numpy(), [[[[4, 8]] * 3]])
