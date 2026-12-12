from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rivet import Generator, RandomContext, Tensor


@pytest.mark.parametrize(
    "dtype",
    [
        "uint8",
        "uint32",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
)
def test_eye_and_full_like(dtype):
    for rows, cols, k in [(3, 3, 0), (3, 4, 1), (4, 3, -1), (4, 0, 0), (1, 3, 9)]:
        x = Tensor.eye(rows, cols, diagonal=k, dtype=dtype)
        assert x.dtype == dtype
        np.testing.assert_array_equal(
            x.astype("float64").numpy(), np.eye(rows, cols, k=k)
        )
        y = x.t().full_like(7)
        assert y.dtype == dtype and y.is_contiguous() and not y.same_storage(x)
        np.testing.assert_array_equal(
            y.astype("float64").numpy(), np.full((cols, rows), 7)
        )


@pytest.mark.parametrize("endpoint", [False, True])
def test_spaced_values_and_exact_integer_endpoints(endpoint):
    for n in [0, 1, 2, 7]:
        x = Tensor.linspace(-2, 3, n, endpoint=endpoint, dtype="float64")
        y = Tensor.logspace(-2, 3, n, base=2, endpoint=endpoint, dtype="float64")
        np.testing.assert_allclose(
            x.numpy(), np.linspace(-2, 3, n, endpoint=endpoint), atol=1e-15
        )
        np.testing.assert_allclose(
            y.numpy(), np.logspace(-2, 3, n, base=2, endpoint=endpoint)
        )
    x = Tensor.linspace(-(2**63), 2**63 - 1, 3, dtype="int64")
    assert x.numpy().tolist() == [-(2**63), 0, 2**63 - 1]
    np.testing.assert_array_equal(
        Tensor.linspace(1e308, -1e308, 3, dtype="float64").numpy(), [1e308, 0, -1e308]
    )
    with pytest.raises(ValueError):
        Tensor.logspace(0, 3, 4, base=-1)


@pytest.mark.parametrize("indexing", ["ij", "xy"])
def test_coordinate_grid_aliases_preserve_offsets(indexing):
    vectors = [Tensor.arange(10)[1::3], Tensor.arange(3), Tensor.arange(2)]
    reference = np.meshgrid(*(x.numpy() for x in vectors), indexing=indexing)
    views = Tensor.meshgrid(vectors, indexing=indexing)
    for view, x, ref in zip(views, vectors, reference, strict=True):
        assert view.same_storage(x)
        np.testing.assert_array_equal(view.numpy(), ref)
    grid = Tensor.cartesian_grid(vectors, indexing=indexing)
    assert grid.is_contiguous() and not grid.same_storage(vectors[0])
    np.testing.assert_array_equal(grid.numpy(), np.stack(reference, axis=-1))
    assert Tensor.cartesian_grid([Tensor.arange(0), Tensor.arange(2)]).shape == (
        0,
        2,
        2,
    )


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_sequence_mask_excludes_padding_and_keeps_real_zero(padding_side):
    x = Tensor.arange(12, dtype="float32").reshape((3, 4)).t()
    rows = [x, x[:2], x[:0]]
    batch, lengths = Tensor.pad_sequence(
        rows, float("nan"), padding_side=padding_side, return_lengths=True
    )
    assert batch.shape == (3, 4, 3)
    assert lengths.numpy().tolist() == [4, 2, 0]
    mask = lengths.lengths_to_mask(padding_side=padding_side).unsqueeze(-1)
    expected = np.array([[1] * 4, [1, 1, 0, 0], [0] * 4])
    if padding_side == "left":
        expected = expected[:, ::-1]
    np.testing.assert_array_equal(mask.numpy()[..., 0], expected)
    np.testing.assert_array_equal(
        batch.masked_sum(mask, 1).numpy(), np.nansum(batch.numpy(), axis=1)
    )
    means = batch.masked_mean(mask, dim=(1, 2), keepdim=True)
    np.testing.assert_allclose(
        means.numpy().reshape(-1), [x.numpy().mean(), x[:2].numpy().mean(), 0.0]
    )
    assert batch.masked_mean(mask).item() == pytest.approx(np.nanmean(batch.numpy()))
    assert Tensor.pad_sequence([x[:0], x[:0]]).shape == (2, 0, 3)
    assert Tensor.pad_sequence([x, x[:2]]).shape == (2, 4, 3)
    assert lengths.lengths_to_mask(6).shape == (3, 6)
    assert Tensor.arange(0).lengths_to_mask().shape == (0, 0)
    with pytest.raises(ValueError):
        lengths.lengths_to_mask(3)
    with pytest.raises(ValueError):
        Tensor([-1, 0]).lengths_to_mask()


def test_masked_reductions_broadcast_and_integer_mean():
    x = Tensor([2**53 + 1, 2**53 + 3], dtype="int64")
    mask = Tensor([[1], [0], [255]], dtype="uint8")
    assert x.masked_mean(mask, -1).numpy().tolist() == [2**53 + 2, 0, 2**53 + 2]
    assert x.masked_sum(mask, []).shape == (3, 2)
    assert Tensor.ones((2, 0)).masked_mean(Tensor.ones((1,), dtype="uint8")).item() == 0
    with pytest.raises(ValueError):
        x.masked_mean(mask, [1, -1])
    with pytest.raises(ValueError):
        x.masked_sum(x)
    with pytest.raises(ValueError):
        Tensor.pad_sequence([])


def test_counts_and_histograms_match_numpy():
    x = Tensor([0, 99, 2, 99, 2, 99, 4], dtype="int64")[::2]
    weights = Tensor([0.25, 7.0, 0.5, 7.0, -0.25, 7.0, 3.0])[::2]
    for w in [None, weights]:
        ref = None if w is None else w.numpy()
        np.testing.assert_allclose(
            x.bincount(7, weights=w).numpy(),
            np.bincount(x.numpy(), weights=ref, minlength=7),
        )
        hist, edges = x.histogram(4, range=(0.0, 4.0), weights=w)
        a, b = np.histogram(x.numpy(), bins=4, range=(0.0, 4.0), weights=ref)
        np.testing.assert_allclose(hist.numpy(), a)
        np.testing.assert_allclose(edges.numpy(), b)
    assert Tensor.arange(0).bincount(3).numpy().tolist() == [0, 0, 0]
    with pytest.raises(ValueError):
        Tensor([-1, 0]).bincount()
    with pytest.raises(ValueError, match="max_bins"):
        Tensor([2**40]).bincount()
    sparse = Tensor([2**53 + 1, -3, 2**53, 2**53 + 1])
    unique, counts = sparse.unique_with_counts()
    assert unique.numpy().tolist() == [-3, 2**53, 2**53 + 1]
    assert counts.numpy().tolist() == [1, 1, 2]
    x = Tensor([np.nan, -0.0, 0.0, np.nan, 1.0, np.inf, -np.inf])
    unique, counts = x.unique_with_counts()
    np.testing.assert_array_equal(unique.numpy(), [-np.inf, 0, 1, np.inf, np.nan])
    np.testing.assert_array_equal(counts.numpy(), [1, 2, 1, 1, 2])
    assert x.histogram(2)[0].numpy().tolist() == [2, 1]


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_generators_replay_and_distribution(dtype):
    gen = Generator(77)
    saved = gen.state
    x = Tensor.rand((10000,), dtype=dtype, generator=gen)
    values = x.astype("float64").numpy()
    assert np.all((values >= 0) & (values < 1))
    assert values.mean() == pytest.approx(0.5, abs=0.02)
    gen.set_state(saved)
    assert x.all_close(x.rand_like(generator=gen), 0, 0)
    normal = Tensor.randn((10000,), dtype=dtype, seed=17)
    assert normal.all_close(normal.randn_like(seed=17), 0, 0)
    values = normal.astype("float64").numpy()
    assert abs(values.mean()) < 0.04 and abs(values.std() - 1) < 0.04
    assert Tensor.rand((), seed=42).shape == ()
    assert Tensor.randn((0, 4), seed=42).shape == (0, 4)


def test_worker_count_does_not_change_logically_partitioned_draws():
    root = RandomContext(9, 3).tensor_stream()
    state = root.state

    def sample(i):
        child = root.fork(i)
        ids = Tensor.randperm(12, generator=child)
        choices = Tensor([0.0, 1.0, 2.0]).multinomial(4, True, generator=child)
        return ids.numpy().tolist(), choices.numpy().tolist()

    expected = [sample(i) for i in range(20)]
    for workers in (1, 4):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            assert list(pool.map(sample, reversed(range(20)))) == expected[::-1]
    assert root.state == state and RandomContext(9, 4).tensor_stream().state != state
    assert sorted(Tensor.randperm(12, seed=0).numpy()) == list(range(12))
    assert Tensor.randint(2**53 + 1, 2**53 + 2, (), seed=1).item() == 2**53 + 1
    assert Tensor.randint(-(2**63), 2**63, (12,), seed=0).shape == (12,)
    with pytest.raises(ValueError):
        Tensor.randint(-1, 2, (1,), dtype="uint8")
    with pytest.raises(ValueError):
        Tensor.rand((3,), seed=0, generator=root)


def test_sampling_ignores_zero_categories_and_is_transactional():
    weights = Tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]]).t()
    draws = weights.multinomial(12000, True, seed=13).numpy()
    assert np.all(draws[1] == 1)
    assert np.mean(draws[0] == 2) == pytest.approx(0.75, abs=0.025)
    assert set(weights[0].multinomial(2, seed=42).numpy()) == {0, 2}
    assert weights.categorical(seed=5).shape == (2,)
    assert weights[1].categorical(seed=5).item() == 1
    assert weights.multinomial(0, seed=1).shape == (2, 0)
    gen = Generator(24)
    for bad in [0.0, -1.0, np.inf, np.nan]:
        with pytest.raises(ValueError):
            Tensor([[1.0, 1.0], [0.0, bad]]).categorical(generator=gen)
        assert gen.state == 24
    with pytest.raises(ValueError):
        weights.multinomial(2, False, generator=gen)
    assert gen.state == 24
