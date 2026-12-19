from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import rivet


def scan(arrow_file: Path) -> rivet.vision.Pipeline:
    return rivet.vision.scan_arrow([arrow_file])


def labels(batch: dict[str, Any]) -> list[int]:
    values = batch["labels"]
    return values.tolist() if hasattr(values, "tolist") else list(values)


def test_decode_batch(arrow_file: Path) -> None:
    batch = next(scan(arrow_file).decode_image().batch(8).execute())

    assert isinstance(batch["images"], np.ndarray)
    assert isinstance(batch["labels"], np.ndarray)
    assert batch["images"].shape == (8, 32, 32, 3)
    assert batch["images"].dtype == np.uint8
    assert batch["labels"].dtype == np.int64
    assert batch["dtype"] == "uint8"
    assert batch["layout"] == "NHWC"


@pytest.mark.parametrize("layout", ["HWC", "CHW"])
def test_pad_image_batch_returns_valid_pixels(layout) -> None:
    a = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)[:, ::-1, :]
    b = np.full((3, 1, 3), 4, dtype=np.uint8)
    inputs = [a, b] if layout == "HWC" else [x.transpose(2, 0, 1) for x in (a, b)]
    batch = rivet.vision.pad_image_batch(
        inputs, [7, 9], layout=layout, pad_to_multiple_of=4, fill=99
    )
    expected = np.full((2, 4, 4, 3), 99, dtype=np.uint8)
    expected[0, :2, :3] = a
    expected[1, :3, :1] = b
    mask = np.zeros((2, 4, 4), dtype=np.uint8)
    mask[0, :2, :3] = 1
    mask[1, :3, :1] = 1
    if layout == "CHW":
        expected = expected.transpose(0, 3, 1, 2)
    np.testing.assert_array_equal(batch["images"], expected)
    np.testing.assert_array_equal(batch["valid_mask"], mask)
    assert batch["labels"].tolist() == [7, 9]
    assert batch["layout"] == {"HWC": "NHWC", "CHW": "NCHW"}[layout]


def test_resize(arrow_file: Path) -> None:
    batch = next(scan(arrow_file).decode_image().resize(24, 20).batch(2).execute())

    assert batch["images"].shape == (2, 20, 24, 3)
    assert batch["dtype"] == "uint8"


def test_phase5_geometry_facade(arrow_file: Path) -> None:
    corners = [(0.0, 0.0), (31.0, 0.0), (31.0, 31.0), (0.0, 31.0)]
    batch = next(
        scan(arrow_file)
        .decode_image()
        .arbitrary_rotate(0.0, expand=False)
        .random_affine(0.0, scale=(1.0, 1.0))
        .perspective(corners, corners)
        .random_perspective(0.5, probability=0.0)
        .elastic_transform(0.0, 1.0)
        .batch(2)
        .execute()
    )

    assert batch["images"].shape == (2, 32, 32, 3)
    assert batch["images"].dtype == np.uint8


def test_phase5_geometry_rejects_malformed_points(arrow_file: Path) -> None:
    with pytest.raises(ValueError, match=r"four \(x, y\) points"):
        scan(arrow_file).decode_image().perspective([(0.0, 0.0)], []).batch(1).execute()


@pytest.mark.parametrize(
    "interpolation", ["nearest", "bilinear", "bicubic", "lanczos3"]
)
def test_resize_accepts_rivet_interpolation_modes(
    arrow_file: Path, interpolation: str
) -> None:
    batch = next(
        scan(arrow_file).decode_image().resize(24, 20, interpolation).batch(1).execute()
    )

    assert batch["images"].shape == (1, 20, 24, 3)


def test_resize_rejects_unknown_interpolation_mode(arrow_file: Path) -> None:
    with pytest.raises(ValueError, match="unknown interpolation mode"):
        scan(arrow_file).decode_image().resize(24, 20, "unknown-filter")


def test_center_crop(arrow_file: Path) -> None:
    batch = next(scan(arrow_file).decode_image().center_crop(20, 18).batch(2).execute())

    assert batch["images"].shape == (2, 18, 20, 3)


def test_layout_hwc_to_chw(arrow_file: Path) -> None:
    batch = next(scan(arrow_file).decode_image().hwc_to_chw().batch(2).execute())

    assert batch["images"].shape == (2, 3, 32, 32)
    assert batch["layout"] == "NCHW"


def test_normalize_dtype(arrow_file: Path) -> None:
    batch = next(
        scan(arrow_file)
        .decode_image()
        .normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        .batch(2)
        .execute()
    )

    assert batch["images"].dtype == np.float32
    assert batch["dtype"] == "float32"


def test_normalize_then_hwc_to_chw(arrow_file: Path) -> None:
    batch = next(
        scan(arrow_file)
        .decode_image()
        .normalize([0.5], [0.5])
        .hwc_to_chw()
        .batch(2)
        .execute()
    )

    assert batch["images"].shape == (2, 3, 32, 32)
    assert batch["images"].dtype == np.float32
    assert batch["layout"] == "NCHW"


def test_skip_take(arrow_file: Path) -> None:
    base = next(scan(arrow_file).decode_image().batch(8).execute())
    subset = next(scan(arrow_file).skip(2).take(3).decode_image().batch(4).execute())

    assert subset["images"].shape == (3, 32, 32, 3)
    assert labels(subset) == labels(base)[2:5]


def test_drop_last(arrow_file: Path) -> None:
    loader = scan(arrow_file).take(3).decode_image().batch(4, drop_last=True).execute()

    with pytest.raises(StopIteration):
        next(loader)


def test_take_larger_than_dataset(arrow_file: Path) -> None:
    dataset = rivet.vision.ArrowDataset([arrow_file])
    batch = next(
        scan(arrow_file).take(len(dataset) + 10).decode_image().batch(4).execute()
    )

    assert batch["images"].shape == (4, 32, 32, 3)


def test_skip_larger_than_dataset(arrow_file: Path) -> None:
    dataset = rivet.vision.ArrowDataset([arrow_file])
    loader = scan(arrow_file).skip(len(dataset) + 10).decode_image().batch(4).execute()

    with pytest.raises(StopIteration):
        next(loader)


def test_batch_zero_rejected(arrow_file: Path) -> None:
    # Builders are infallible; validation surfaces at execute/compile.
    with pytest.raises(ValueError, match="batch size"):
        scan(arrow_file).decode_image().batch(0).execute()


def test_resize_before_decode_rejected(arrow_file: Path) -> None:
    with pytest.raises(ValueError, match="decoded"):
        scan(arrow_file).resize(16, 16).batch(1).execute()


@pytest.mark.parametrize("workers", [0, 4])
def test_take_after_random_crop_matches_explicit_source_selection(
    arrow_file: Path, workers: int
) -> None:
    original = next(
        scan(arrow_file)
        .decode_image()
        .random_crop(32, 32, padding=4)
        .take(4)
        .shuffle(11)
        .workers(workers)
        .batch(4)
        .execute()
    )
    pushed = next(
        scan(arrow_file)
        .take(4)
        .shuffle(11)
        .decode_image()
        .random_crop(32, 32, padding=4)
        .workers(workers)
        .batch(4)
        .execute()
    )
    assert np.array_equal(original["images"], pushed["images"])
    assert np.array_equal(original["labels"], pushed["labels"])


def test_shuffle_before_take_matches_full_permutation(arrow_file: Path) -> None:
    full = next(scan(arrow_file).decode_image().shuffle(11).batch(16).execute())
    subset = next(
        scan(arrow_file).decode_image().shuffle(11).take(4).batch(4).execute()
    )
    assert np.array_equal(subset["images"], full["images"][:4])
    assert np.array_equal(subset["labels"], full["labels"][:4])


def test_padded_crop_stays_before_normalize(arrow_file: Path) -> None:
    batch = next(
        scan(arrow_file)
        .decode_image()
        .random_crop(40, 40, padding=4)
        .normalize([0.5], [0.5])
        .take(4)
        .batch(4)
        .execute()
    )
    assert np.all(batch["images"][:, :4, :, :] == -1.0)
    assert np.all(batch["images"][:, -4:, :, :] == -1.0)


def test_decode_twice_rejected(arrow_file: Path) -> None:
    with pytest.raises(ValueError, match="encoded"):
        scan(arrow_file).decode_image().decode_image().batch(1).execute()


def test_resize_after_normalize_rejected(arrow_file: Path) -> None:
    with pytest.raises(ValueError, match="uint8 HWC"):
        (
            scan(arrow_file)
            .decode_image()
            .normalize([0.5], [0.5])
            .resize(16, 16)
            .batch(1)
            .execute()
        )


def test_normalize_channel_mismatch(arrow_file: Path) -> None:
    loader = (
        scan(arrow_file)
        .decode_image()
        .normalize([0.5, 0.5], [0.5, 0.5])
        .batch(1)
        .execute()
    )

    with pytest.raises(ValueError, match="channel count"):
        next(loader)


def test_workers_match_inline(arrow_file: Path) -> None:
    def collect(loader: object) -> list[dict[str, object]]:
        out = []
        while True:
            try:
                out.append(next(loader))  # type: ignore[arg-type]
            except StopIteration:
                return out

    serial = collect(
        scan(arrow_file).take(64).decode_image().resize(16, 16).batch(8).execute()
    )
    pooled = collect(
        scan(arrow_file)
        .take(64)
        .decode_image()
        .resize(16, 16)
        .workers(4)
        .batch(8)
        .execute()
    )

    assert len(serial) == len(pooled) == 8
    for serial_batch, pooled_batch in zip(serial, pooled):
        assert np.array_equal(serial_batch["images"], pooled_batch["images"])
        assert serial_batch["labels"].tolist() == pooled_batch["labels"].tolist()


def test_prefetch_matches_inline(arrow_file: Path) -> None:
    def collect(loader: object) -> list[dict[str, object]]:
        out = []
        while True:
            try:
                out.append(next(loader))  # type: ignore[arg-type]
            except StopIteration:
                return out

    serial = collect(
        scan(arrow_file).take(64).decode_image().resize(16, 16).batch(8).execute()
    )
    prefetched = collect(
        scan(arrow_file)
        .take(64)
        .decode_image()
        .resize(16, 16)
        .workers(3)
        .prefetch_batches(4)
        .batch(8)
        .execute()
    )

    assert len(serial) == len(prefetched) == 8
    for a, b in zip(serial, prefetched):
        assert np.array_equal(a["images"], b["images"])
        assert a["labels"].tolist() == b["labels"].tolist()


def test_loader_for_loop_matches_manual_next(arrow_file: Path) -> None:
    loader = (
        scan(arrow_file)
        .take(24)
        .decode_image()
        .resize(16, 16)
        .workers(3)
        .prefetch_batches(2)
        .batch(8)
        .execute()
    )

    manual: list[dict[str, object]] = []
    while True:
        try:
            manual.append(next(loader))
        except StopIteration:
            break

    loader = (
        scan(arrow_file)
        .take(24)
        .decode_image()
        .resize(16, 16)
        .workers(3)
        .prefetch_batches(2)
        .batch(8)
        .execute()
    )
    looped: list[dict[str, object]] = [batch for batch in loader]

    assert len(looped) == len(manual) == 3
    for a, b in zip(looped, manual):
        assert np.array_equal(a["images"], b["images"])
        assert a["labels"].tolist() == b["labels"].tolist()


def test_loader_iterator_protocol(arrow_file: Path) -> None:
    loader = scan(arrow_file).take(8).decode_image().batch(8).execute()

    # Standard iterator protocol: iter() is idempotent, exhaustion is
    # sticky and surfaces as StopIteration.
    assert iter(loader) is loader
    batches = list(loader)
    assert len(batches) == 1
    assert list(loader) == []


def test_random_crop_shape_and_dtype(arrow_file: Path) -> None:
    batch = next(
        scan(arrow_file)
        .take(4)
        .decode_image()
        .random_crop(32, 32, padding=4)
        .shuffle(11)
        .batch(4)
        .execute()
    )

    assert batch["images"].shape == (4, 32, 32, 3)
    assert batch["images"].dtype == np.uint8


def test_random_crop_varies_with_seed(arrow_file: Path) -> None:
    def first_images(seed: int) -> np.ndarray:
        batch = next(
            scan(arrow_file)
            .take(4)
            .decode_image()
            .random_crop(32, 32, padding=4)
            .shuffle(seed)
            .batch(4)
            .execute()
        )
        return batch["images"]

    outputs = [first_images(seed) for seed in range(8)]
    assert any(not np.array_equal(outputs[0], other) for other in outputs[1:]), (
        "different seeds must produce different crops"
    )


def test_random_horizontal_flip_extremes(arrow_file: Path) -> None:
    base = next(scan(arrow_file).take(4).decode_image().batch(4).execute())

    flipped = next(
        scan(arrow_file)
        .take(4)
        .decode_image()
        .random_horizontal_flip(1.0)
        .batch(4)
        .execute()
    )
    assert np.array_equal(flipped["images"], base["images"][:, :, ::-1, :])

    unchanged = next(
        scan(arrow_file)
        .take(4)
        .decode_image()
        .random_horizontal_flip(0.0)
        .batch(4)
        .execute()
    )
    assert np.array_equal(unchanged["images"], base["images"])


def test_random_ops_deterministic_across_workers(arrow_file: Path) -> None:
    def collect(loader: object) -> list[dict[str, object]]:
        out = []
        while True:
            try:
                out.append(next(loader))  # type: ignore[arg-type]
            except StopIteration:
                return out

    def build(workers: int, prefetch: int) -> object:
        return (
            scan(arrow_file)
            .take(64)
            .decode_image()
            .random_crop(32, 32, padding=4)
            .random_horizontal_flip(0.5)
            .shuffle(13)
            .workers(workers)
            .prefetch_batches(prefetch)
            .batch(8)
            .execute()
        )

    serial = collect(build(0, 0))
    pooled = collect(build(4, 2))

    assert len(serial) == len(pooled) == 8
    for serial_batch, pooled_batch in zip(serial, pooled):
        assert np.array_equal(serial_batch["images"], pooled_batch["images"])
        assert serial_batch["labels"].tolist() == pooled_batch["labels"].tolist()


def test_pipeline_seed_and_epoch_namespace(arrow_file: Path) -> None:
    def first_images(epoch: int) -> np.ndarray:
        return next(
            scan(arrow_file)
            .take(8)
            .decode_image()
            .random_crop(32, 32, padding=4)
            .seed(31)
            .shuffle()
            .epoch(epoch)
            .batch(8)
            .execute()
        )["images"]

    assert np.array_equal(first_images(2), first_images(2))
    assert not np.array_equal(first_images(2), first_images(3))


def test_composition_controls_deterministic_across_workers(arrow_file: Path) -> None:
    def collect(loader: object) -> list[dict[str, object]]:
        out = []
        while True:
            try:
                out.append(next(loader))  # type: ignore[arg-type]
            except StopIteration:
                return out

    augment = rivet.vision.Transform().brightness(10)
    choices = [
        rivet.vision.Transform().invert(),
        rivet.vision.Transform().brightness(3),
    ]
    order = rivet.vision.Transform().contrast(0.8).invert()

    def build(workers: int, prefetch: int) -> object:
        return (
            scan(arrow_file)
            .take(16)
            .decode_image()
            .random_apply(0.5, augment)
            .random_choice(choices)
            .random_order(order)
            .shuffle(29)
            .epoch(4)
            .workers(workers)
            .prefetch_batches(prefetch)
            .batch(4)
            .execute()
        )

    serial = collect(build(0, 0))
    pooled = collect(build(4, 2))
    assert len(serial) == len(pooled) == 4
    for serial_batch, pooled_batch in zip(serial, pooled):
        assert np.array_equal(serial_batch["images"], pooled_batch["images"])
        assert serial_batch["labels"].tolist() == pooled_batch["labels"].tolist()


def test_random_horizontal_flip_probability_range(arrow_file: Path) -> None:
    # Builders are infallible; validation surfaces at execute/compile.
    with pytest.raises(ValueError, match="probability"):
        (scan(arrow_file).decode_image().random_horizontal_flip(1.5).batch(1).execute())
