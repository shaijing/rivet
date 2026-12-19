"""Vision transforms traced into the same StableHLO function as Tensor ops."""

import numpy as np
import pytest

import rivet as rv


def tensor(a):
    return rv.Tensor.from_numpy(np.asarray(a))


def test_image_chain_dynamic_arguments_and_portable_lowering():
    images = np.arange(72, dtype=np.uint8).reshape(2, 3, 4, 3)
    padded = np.pad(images, ((0, 0), (1, 1), (1, 1), (0, 0)))
    x = tensor(images)
    mean = [0.25, 0.5, 0.75]
    std = [0.5, 0.25, 0.1]

    def transform(x, origins, mask):
        crop = x.image_crop(origins, (2, 3), padding=1)
        flipped = crop.image_flip(mask=mask)
        return flipped.image_normalize(mean, std).image_layout("nhwc", "nchw")

    compiled = rv.jit(transform)
    for origins, flags in [([[0, 1], [3, 3]], [0, 1]), ([[2, 2], [1, 0]], [1, 0])]:
        args = [x, tensor(np.int32(origins)), tensor(np.uint8(flags))]
        expected = np.stack(
            [
                padded[b, i : i + 2, j : j + 3][:, :: -1 if flags[b] else 1]
                for b, (i, j) in enumerate(origins)
            ]
        )
        expected = ((expected.astype(np.float32) / 255 - mean) / std).transpose(
            0, 3, 1, 2
        )
        for call in [transform, compiled]:
            np.testing.assert_allclose(call(*args).numpy(), expected, atol=1e-6)
    assert compiled.cache_info().misses == 1
    text = rv.make_ir(transform, args).stablehlo_ir()
    for name in (
        "pad",
        "gather",
        "reverse",
        "select",
        "convert",
        "multiply",
        "add",
        "transpose",
    ):
        assert "stablehlo." + name in text
    assert "custom_call" not in text


def test_single_image_and_channel_first():
    a = np.arange(24, dtype=np.uint8).reshape(3, 4, 2)
    x = tensor(a)
    origin = tensor(np.array([9, -1], np.int64))

    def transform(x, origin):
        return (
            x.image_to_tensor()
            .image_crop(origin, (2, 2), layout="chw")
            .image_flip("vertical", layout="chw")
            .image_normalize([0.5], [0.5], layout="chw")
        )

    expected = (a[:0:-1, :2].transpose(2, 0, 1).astype(np.float32) / 255 - 0.5) / 0.5
    np.testing.assert_allclose(
        rv.jit(transform)(x, origin).numpy(), expected, atol=1e-6
    )
    assert (
        "stablehlo.dynamic_slice" in rv.make_ir(transform, [x, origin]).stablehlo_ir()
    )
    with pytest.raises(ValueError):
        x.image_normalize([0.0], [0.0])
    with pytest.raises(ValueError):
        x.image_flip(mask=tensor(np.uint8([1, 0])))


def test_window_derivatives_and_batched_gather():
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = tensor(a)
    starts = tensor(np.array([[1, 1], [9, -1]], np.int32))
    f = lambda v: v.batch_dynamic_slice(starts, (2, 2))
    expected = np.stack([a[0, 1:, 1:3], a[1, 1:, :2]])
    np.testing.assert_array_equal(rv.jvp(f, x, x)[1].numpy(), expected)
    np.testing.assert_array_equal(rv.jet(f, x, [x])[1][0].numpy(), expected)
    grad = np.zeros_like(a)
    grad[0, 1:, 1:3] = 1
    grad[1, 1:, :2] = 1
    np.testing.assert_array_equal(rv.grad(lambda v: f(v).sum(), x).numpy(), grad)
    indices = tensor(np.array([[[0], [1]], [[2], [2]]], np.int32))
    gather = rv.jit(lambda v, i: v.batch_gather(i))
    np.testing.assert_array_equal(
        gather(x, indices).numpy(), a[[[0], [1]], [[0, 1], [2, 2]]]
    )
    expected = np.broadcast_to(np.float32([[1, 1, 0], [0, 0, 2]])[:, :, None], a.shape)
    np.testing.assert_array_equal(
        rv.grad(lambda v: v.batch_gather(indices).sum(), x).numpy(), expected
    )


def test_cifar_batch_shared_origin_and_scalar_mask():
    images = np.arange(128 * 32 * 32 * 3, dtype=np.uint8).reshape(128, 32, 32, 3)
    x = tensor(images)
    origin = tensor(np.array([0, 8], dtype=np.int32))
    mask = tensor(np.array(1, dtype=np.uint8))

    def preprocess(x, origin, mask):
        x = x.image_crop(origin, (32, 32), padding=4).image_flip(mask=mask)
        return x.image_to_tensor().image_normalize([0.5], [0.5], layout="nchw")

    expected = np.pad(images, ((0, 0), (4, 4), (4, 4), (0, 0)))[:, :32, 8:40]
    expected = expected[:, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32)
    np.testing.assert_allclose(
        rv.jit(preprocess)(x, origin, mask).numpy(), expected / 127.5 - 1, atol=1e-6
    )


def test_jit_nested_image_maps_reuse_one_program():
    images = np.arange(2 * 3 * 4 * 5 * 3, dtype=np.uint8).reshape(2, 3, 4, 5, 3)
    mean = np.float32([0.1, 0.2, 0.3])
    std = np.float32([0.2, 0.4, 0.5])
    calls = []

    def sample(x, origin, flag):
        calls.append((x.shape, origin.shape, flag.shape))
        y = x.image_crop(origin, (3, 4), padding=1)
        y = y.image_flip("vertical", mask=flag)
        return y.image_normalize(mean.tolist(), std.tolist()).image_layout("hwc", "chw")

    nested = rv.vmap(rv.vmap(sample))
    compiled = rv.jit(nested)
    padded = np.pad(images, ((0, 0), (0, 0), (1, 1), (1, 1), (0, 0)))
    for step in range(2):
        starts = (np.arange(12, dtype=np.int32).reshape(2, 3, 2) + step) % 4
        flags = (np.arange(6, dtype=np.uint8).reshape(2, 3) + step) % 2
        args = [tensor(a) for a in (images, starts, flags)]
        expected = np.empty((2, 3, 3, 3, 4), dtype=np.float32)
        for b, n in np.ndindex(2, 3):
            i, j = starts[b, n]
            crop = padded[b, n, i : i + 3, j : j + 4]
            if flags[b, n]:
                crop = crop[::-1]
            expected[b, n] = ((crop / np.float32(255) - mean) / std).transpose(2, 0, 1)
        np.testing.assert_allclose(compiled(*args).numpy(), expected, atol=1e-6)

    assert calls == [((4, 5, 3), (2,), ())]
    assert compiled.cache_info().misses == 1
    assert compiled.cache_info().hits == 1
    hlo = rv.make_ir(nested, args).stablehlo_ir()
    assert hlo.count('"stablehlo.gather"') == 1
    assert "custom_call" not in hlo
    assert "tensor<2x3x1x1x3xf32>" not in hlo


def test_shared_augmentation_per_group_and_channel_first():
    data = np.arange(2 * 3 * 3 * 4 * 5, dtype=np.uint8).reshape(2, 3, 3, 4, 5)
    args = [tensor(data), tensor(np.int32([[0, 1], [1, 0]])), tensor(np.uint8([0, 1]))]

    def transform(x, origin, flag):
        x = x.image_crop(origin, (3, 4), layout="chw")
        return x.image_flip(mask=flag, layout="chw").image_to_tensor(layout="chw")

    expected = np.stack([data[0, :, :, :3, 1:], data[1, :, :, 1:, :4][..., ::-1]])
    for f in [rv.vmap(transform), rv.vmap(rv.vmap(transform, (0, None, None)))]:
        np.testing.assert_allclose(
            rv.jit(f)(*args).numpy(), expected.astype(np.float32) / 255, atol=1e-7
        )


def test_empty_batch_and_invalid_parameters():
    x = tensor(np.zeros((0, 3, 4, 3), dtype=np.uint8))
    origins = tensor(np.empty((0, 2), dtype=np.int32))
    flags = tensor(np.empty((0,), dtype=np.uint8))

    def transform(x, origins, flags):
        y = x.image_crop(origins, (2, 3)).image_flip(mask=flags)
        return y.image_to_tensor().image_normalize([0.5], [0.5], layout="chw")

    for f in (transform, rv.jit(transform), rv.jit(rv.vmap(transform))):
        assert f(x, origins, flags).shape == (0, 3, 2, 3)
    with pytest.raises(ValueError):
        x.image_crop(tensor(np.int32([[1, 1]])), (2, 2))
    with pytest.raises(ValueError):
        x.image_flip(mask=tensor(np.uint8([1])))
