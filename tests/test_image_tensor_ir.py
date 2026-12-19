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
    f = lambda v: v.dynamic_slice(starts, (2, 2))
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


def test_image_vmap_ad_both_orders_and_portable_stablehlo():
    # Distinct channels, padding and a nonuniform cotangent make layout and
    # crop mistakes observable even in the reverse pass.
    x = np.arange(36, dtype=np.float32).reshape(2, 3, 3, 2) % 9
    dx, ddx = x % 3 - 1, x % 5 - 2
    origins = np.int32([[0, 1], [2, 2]])
    flags = np.uint8([0, 1])
    seed = np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2) - 6
    args = [tensor(a) for a in (x, origins, flags, dx, ddx, seed)]

    def sample(image, origin, flag):
        crop = image.image_crop(origin, (2, 2), padding=1).image_flip(mask=flag)
        y = crop.image_normalize([1.0, 2.0], [2.0, 0.5])
        return y.image_layout("hwc", "chw").square()

    def derivatives(f, image, direction, acceleration, cotangent):
        y, dy = rv.jvp(f, image, direction)
        _, pullback = rv.vjp(f, image)
        adjoint = pullback(cotangent)
        _, (first, second) = rv.jet(f, image, [direction, acceleration])
        return y, dy, adjoint, first, second

    def inner(image, origin, flag, *tangents):
        return derivatives(lambda t: sample(t, origin, flag), image, *tangents)

    def outer(images, starts, masks, *tangents):
        return derivatives(
            lambda t: rv.vmap(sample)(t, starts, masks), images, *tangents
        )

    def window(values):
        padded = np.pad(values, ((0, 0), (1, 1), (1, 1), (0, 0)))
        return np.stack([padded[0, :2, 1:3], padded[1, 2:4, 2:4][:, ::-1]]).transpose(
            0, 3, 1, 2
        )

    mean = np.float32([1, 2])[:, None, None]
    std = np.float32([2, 0.5])[:, None, None]
    z = (window(x) - mean) / std
    dz, ddz = window(dx) / std, window(ddx) / std
    dz_seed = (2 * z * seed / std).transpose(0, 2, 3, 1)
    adjoint = np.zeros_like(x)
    adjoint[0, 0, :2] = dz_seed[0, 1]
    adjoint[1, 1:, 1:] = dz_seed[1, :, ::-1]
    expected = (z**2, 2 * z * dz, adjoint, 2 * z * dz, 2 * (dz**2 + z * ddz))

    clients = [rv.XlaClient.cpu()]
    if rv.XlaClient.cuda_device_count():
        clients.append(rv.XlaClient.cuda())
    for f in (outer, rv.vmap(inner)):
        hlo = rv.make_ir(f, args).stablehlo_ir()
        assert "custom_call" not in hlo
        portable = [client.compile_stablehlo(hlo) for client in clients]
        for call in (f, rv.jit(f), *portable):
            for actual, ref in zip(call(*args), expected, strict=True):
                np.testing.assert_array_equal(actual.numpy(), ref)


def signed_states(values):
    return np.asarray(values, dtype=np.uint64).view(np.int64)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_random_image_ir_matches_semantic_streams(device):
    if device != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires PJRT CUDA")
    client = rv.XlaClient.cpu() if device == "cpu" else rv.XlaClient.cuda(0)
    ctx = rv.RandomContext(2**64 - 1, 7)

    def augment(x, sample_id):
        crop, flip = ctx.batch_states_many(
            sample_id, [("RandomCrop", 1), "RandomHorizontalFlip"]
        )
        y, crop = x.image_random_crop(crop, (2, 4), padding=1)
        y, flip = y.image_random_horizontal_flip(flip, 0.37)
        return y, crop, flip

    images = np.arange(4 * 3 * 4 * 3, dtype=np.uint8).reshape(4, 3, 4, 3)
    padded = np.pad(images, ((0, 0), (1, 1), (1, 1), (0, 0)))
    ids = [7, 2**64 - 1, 0, 7]
    pixels, crops, flips = [], [], []
    for image, sample_id in zip(padded, ids, strict=True):
        crop = ctx.stream(sample_id, "RandomCrop", 1)
        flip = ctx.stream(sample_id, "RandomHorizontalFlip")
        top = crop.gen_range_usize(0, 4)
        left = crop.gen_range_usize(0, 3)
        y = image[top : top + 2, left : left + 4]
        pixels.append(y[:, ::-1] if flip.gen_bool(0.37) else y)
        crops.append(crop.state)
        flips.append(flip.state)
    expected = np.stack(pixels), signed_states(crops), signed_states(flips)
    host = [tensor(images), tensor(signed_states(ids))]
    hlo = rv.make_ir(rv.vmap(augment), host).stablehlo_ir()
    assert "custom_call" not in hlo and "stablehlo.xor" in hlo
    args = [x.to_device(device) for x in host]
    for outputs in (
        augment(*args),
        client.jit(rv.vmap(augment))(*args),
        rv.vmap(client.jit(augment))(*args),
        client.compile_stablehlo(hlo)(*host),
    ):
        for actual, ref in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(actual.cpu().numpy(), ref)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_epoch_streams_share_a_single_dispatch(device):
    if device != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires PJRT CUDA")
    ids = [0, 3, 2**64 - 1, 3]
    samples = tensor(signed_states(ids)).to_device(device)
    for epoch in [0, 1, 2**64 - 1]:
        ctx = rv.RandomContext(42, epoch)
        ops = [("RandomCrop", 1), ("RandomHorizontalFlip", 0)]
        before = rv.XlaClient.thread_execute_count()
        states = ctx.batch_states_many(samples, ops)
        assert rv.XlaClient.thread_execute_count() - before == 1
        for state, (name, occurrence) in zip(states, ops, strict=True):
            expected = signed_states(
                [ctx.stream(i, name, occurrence).state for i in ids]
            )
            assert state.device == device
            np.testing.assert_array_equal(state.cpu().numpy(), expected)
    assert ctx.batch_states_many(samples, []) == []


def test_random_state_reordering_and_nested_maps():
    context = rv.RandomContext(42)
    ids = np.array([[7, 9, 0], [1, 0, 7]], dtype=np.int64)
    for epoch in [0, 1]:
        ctx = context.with_epoch(epoch)
        for occurrence in [0, 1]:

            def states(x, ctx=ctx, occurrence=occurrence):
                return ctx.batch_states(x, "RandomCrop", occurrence)

            expected = signed_states(
                [ctx.stream(int(i), "RandomCrop", occurrence).state for i in ids.flat]
            ).reshape(ids.shape)
            np.testing.assert_array_equal(
                rv.jit(rv.vmap(rv.vmap(states)))(tensor(ids)).numpy(), expected
            )
            for row, ref in zip(ids, expected, strict=True):
                np.testing.assert_array_equal(states(tensor(row)).numpy(), ref)
    assert context.batch_states(
        tensor(np.empty(0, dtype=np.int64)), "RandomCrop"
    ).shape == (0,)


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_shared_state_chw_and_single_window(probability):
    x = np.arange(36, dtype=np.uint8).reshape(2, 3, 2, 3)
    state = rv.Tensor.rng_state(72)
    g = rv.Generator(72)
    y, state = tensor(x).image_random_crop(state, (2, 3), layout="nchw")
    for _ in range(2):
        g.gen_range_usize(0, 1)
    y, state = y.image_random_horizontal_flip(state, probability, layout="nchw")
    ref = x[:, :, :, ::-1] if g.gen_bool(probability) else x
    np.testing.assert_array_equal(y.numpy(), ref)
    assert state.shape == () and state.numpy() == signed_states(g.state)


def test_random_image_validation_and_empty_batches():
    x = rv.Tensor.ones((2, 4, 4, 3), dtype="uint8")
    state = rv.Tensor.rng_state(0)
    for invalid in [float("nan"), -0.1, 1.1]:
        with pytest.raises((ValueError, RuntimeError), match="probability"):
            x.image_random_horizontal_flip(state, invalid)
    for bad in [rv.Tensor.ones((2,)), rv.Tensor.ones((1,), dtype="int64")]:
        with pytest.raises((ValueError, RuntimeError), match="state"):
            x.image_random_crop(bad, (1, 1))
    for size in [(0, 1), (5, 4)]:
        with pytest.raises((ValueError, RuntimeError), match="crop"):
            x.image_random_crop(state, size)
    states = rv.Tensor.ones((0,), dtype="int64")
    y, next_state = x.narrow(0, 0, 0).image_random_crop(states, (2, 2))
    z, next_state = y.image_random_horizontal_flip(next_state)
    assert z.shape == (0, 2, 2, 3) and next_state.shape == (0,)


def test_random_ir_replays_worker_pipeline_across_batch_boundaries(tmp_path):
    from PIL import Image

    folder = tmp_path / "images"
    (folder / "class").mkdir(parents=True)
    images = np.arange(7 * 4 * 5 * 3, dtype=np.uint8).reshape(7, 4, 5, 3)
    for i, image in enumerate(images):
        Image.fromarray(image).save(folder / "class" / f"{i}.png")
    pipeline = (
        rv.vision.scan_image_folder(folder)
        .decode_image()
        .random_crop(4, 3, 1)
        .random_horizontal_flip(0.5)
        .seed(42)
        .epoch(3)
    )
    context = rv.RandomContext(42, 3)

    @rv.jit
    def augment(x, ids):
        crop = context.batch_states(ids, "RandomCrop")
        flip = context.batch_states(ids, "RandomHorizontalFlip")
        x, _ = x.image_random_crop(crop, (3, 4), padding=1)
        return x.image_random_horizontal_flip(flip)[0]

    expected = augment(tensor(images), tensor(np.arange(7, dtype=np.int64))).numpy()
    for workers, batch_size in [(0, 3), (2, 4)]:
        batches = pipeline.workers(workers).batch(batch_size).execute()
        actual = np.concatenate([b["images"] for b in batches])
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_device_prefetch_order_tail_and_early_drop(tmp_path, device):
    from PIL import Image

    if device != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires PJRT CUDA")
    folder = tmp_path / "images"
    (folder / "class").mkdir(parents=True)
    images = np.arange(7 * 4 * 5 * 3, dtype=np.uint8).reshape(7, 4, 5, 3)
    for i, image in enumerate(images):
        Image.fromarray(image).save(folder / "class" / f"{i}.png")
    pipeline = rv.vision.scan_image_folder(folder).decode_image().workers(2).batch(2)
    with pytest.raises(ValueError, match="device_prefetch"):
        pipeline.execute(device_prefetch=1)
    with pytest.raises(ValueError, match="device_prefetch"):
        pipeline.execute(device=device, device_prefetch=-1)
    loader = pipeline.execute(
        device=device, device_prefetch=None if device == "cpu" else 2
    )
    batches = list(loader)
    assert next(loader, None) is None
    assert all(b["images"].device == b["labels"].device == device for b in batches)
    np.testing.assert_array_equal(
        np.concatenate([b["images"].cpu().numpy() for b in batches]), images
    )
    np.testing.assert_array_equal(
        np.concatenate([b["labels"].cpu().numpy() for b in batches]), np.zeros(7)
    )
    sync = pipeline.execute(device=device, device_prefetch=0)
    np.testing.assert_array_equal(next(sync)["images"].cpu().numpy(), images[:2])
    del sync
    early = pipeline.execute(device=device, device_prefetch=1)
    first = next(early)
    del early
    np.testing.assert_array_equal(first["images"].cpu().numpy(), images[:2])
