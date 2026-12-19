"""Portable random streams, channel quantization and padding."""

import numpy as np
import pytest

import rivet as rv

T = rv.Tensor


@pytest.fixture(params=["cpu", "cuda:0"])
def client(request):
    if request.param == "cpu":
        return rv.XlaClient.cpu()
    if not rv.XlaClient.cuda_device_count():
        pytest.skip("CUDA PJRT unavailable")
    return rv.XlaClient.cuda(0)


def compare(client, fn, inputs, expected):
    text = rv.make_ir(fn, inputs).stablehlo_ir()
    assert "custom_call" not in text
    device_inputs = [v.to_device(client.device) for v in inputs]
    for outputs in (
        fn(*device_inputs),
        client.jit(fn)(*device_inputs),
        client.compile_stablehlo(text)(*inputs),
    ):
        for actual, ref in zip(outputs, expected, strict=True):
            a = actual.cpu().numpy()
            if a.dtype.kind == "f":
                np.testing.assert_allclose(a, ref, rtol=1e-12, atol=1e-14)
            else:
                np.testing.assert_array_equal(a, ref)


def test_portable_draw_order(client):
    def draw(state, weights):
        u, state = state.rng_rand((8,))
        z, state = state.rng_randn((5,), dtype="float64")
        i, state = state.rng_randint(-(2**63), 9, (7,))
        p, state = state.rng_randperm(13)
        m, state = state.rng_multinomial(weights, 2)
        r, state = state.rng_multinomial(weights, 6, replacement=True)
        return u, z, i, p, m, r, state

    weights = T([[1.0, 0.0, 5.0], [3.0, 2.0, 1.0]])
    seed = 2**64 - 1
    g = rv.Generator(seed)
    expected = (
        T.rand((8,), generator=g),
        T.randn((5,), dtype="float64", generator=g),
        T.randint(-(2**63), 9, (7,), generator=g),
        T.randperm(13, generator=g),
        weights.multinomial(2, generator=g),
        weights.multinomial(6, replacement=True, generator=g),
        T.rng_state(g.state),
    )
    compare(client, draw, [T.rng_state(seed), weights], [t.numpy() for t in expected])


def test_portable_padded_quantization(client):
    def padded(a, b):
        x, lengths = T.pad_sequence([a, b], padding_side="left", return_lengths=True)
        stacked = T.stack_padded([a, b], (2, 3), -1.0)
        q, s, z = x.quantize_dynamic(-1)
        return (
            lengths,
            stacked,
            s,
            z,
            x.quantize(s, z, axis=-1),
            q.dequantize(s, z, axis=-1),
        )

    a = T([[0.0, 0.0], [-255.0, 510.0]])
    b = T([[-1.0, 4.0]])
    compare(
        client,
        padded,
        [a, b],
        [
            [2, 1],
            [[[0, 0, -1], [-255, 510, -1]], [[-1, 4, -1], [-1, -1, -1]]],
            [1, 2],
            [255, 0],
            [[[255, 0], [0, 255]], [[255, 0], [254, 2]]],
            [[[0, 0], [-255, 510]], [[0, 0], [-1, 4]]],
        ],
    )


def test_subnormal_quantization(client):
    tiny = np.nextafter(0.0, 1.0)
    data = np.array([[-tiny, tiny], [0.0, 255.0]])

    def codes(a):
        q, s, z = a.quantize_dynamic(0)
        return (
            q,
            s,
            z,
            a.quantize(s, z, axis=0),
            q.dequantize(s, z, axis=0, dtype="float64"),
        )

    x = T.from_numpy(data).to_device(client.device)
    for fn in (codes, client.jit(codes)):
        q, s, z, q2, decoded = fn(x)
        np.testing.assert_array_equal(q.cpu().numpy(), [[0, 2], [0, 255]])
        np.testing.assert_array_equal(s.cpu().numpy(), [tiny, 1.0])
        np.testing.assert_array_equal(z.cpu().numpy(), [1, 0])
        np.testing.assert_array_equal(q2.cpu().numpy(), q.cpu().numpy())
        np.testing.assert_array_equal(decoded.cpu().numpy(), data)


@pytest.mark.parametrize("count", [1, 2, 17])
def test_short_batched_integer_rejection(client, count):
    # Almost half of all words are rejected. Each lane must keep its own
    # position in the stream across retries and successive coordinates.
    seeds = np.arange(24, dtype=np.int64).reshape(2, 3, 4)
    values, next_states = [], []
    for seed in seeds.flat:
        g = rv.Generator(int(seed))
        values.append([g.gen_range_usize(0, 2**63 + 1) - 2**63 for _ in range(count)])
        next_states.append(g.state)

    def draw(states):
        return states.rng_randint(-(2**63), 1, (count,))

    compare(
        client,
        draw,
        [T.from_numpy(seeds)],
        [
            np.asarray(values, dtype=np.int64).reshape(*seeds.shape, count),
            np.asarray(next_states, dtype=np.uint64)
            .view(np.int64)
            .reshape(seeds.shape),
        ],
    )
