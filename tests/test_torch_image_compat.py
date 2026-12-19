"""Numerical compatibility checks against torchvision image transforms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import rivet

torch = pytest.importorskip("torch")
transforms = pytest.importorskip("torchvision.transforms")
functional = pytest.importorskip("torchvision.transforms.functional")
InterpolationMode = functional.InterpolationMode
Image = pytest.importorskip("PIL.Image")


def _write_test_image(root: Path) -> tuple[Path, np.ndarray]:
    """Write an RGB image with enough high-frequency detail to expose drift."""
    pixels = np.fromfunction(
        lambda y, x, channel: (17 * y + 29 * x + 53 * channel + x * y) % 256,
        (11, 13, 3),
        dtype=int,
    ).astype(np.uint8)
    image_path = root / "sample.png"
    Image.fromarray(pixels, mode="RGB").save(image_path)
    return image_path, pixels


def _rivet_image(root: Path, pipeline: rivet.vision.Pipeline) -> np.ndarray:
    batch = next(pipeline.batch(1).execute())
    return batch["images"][0]


def test_geometry_and_normalize_match_torchvision(tmp_path: Path) -> None:
    """Crop/flip and normalization have the same values as torchvision."""
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image_path, _ = _write_test_image(class_dir)
    mean = [0.25, 0.5, 0.75]
    std = [0.5, 0.25, 0.125]

    actual = _rivet_image(
        class_dir.parent,
        rivet.vision.scan_image_folder(class_dir.parent)
        .decode_image()
        .center_crop(9, 7)
        .horizontal_flip()
        .normalize(mean, std),
    )
    expected = transforms.Compose(
        [
            transforms.CenterCrop((7, 9)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )(Image.open(image_path).convert("RGB"))

    np.testing.assert_allclose(
        actual,
        expected.numpy().transpose(1, 2, 0),
        rtol=0.0,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("rivet_mode", "torch_mode", "max_error"),
    [
        ("nearest", InterpolationMode.NEAREST, 0),
        ("bilinear", InterpolationMode.BILINEAR, 0),
        ("bicubic", InterpolationMode.BICUBIC, 0),
        ("lanczos3", InterpolationMode.LANCZOS, 0),
    ],
)
def test_resize_matches_torchvision(
    tmp_path: Path,
    rivet_mode: str,
    torch_mode: InterpolationMode,
    max_error: int,
) -> None:
    """Rust separable uint8 resize matches Pillow at each rounding boundary."""
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image_path, _ = _write_test_image(class_dir)

    actual = _rivet_image(
        class_dir.parent,
        rivet.vision.scan_image_folder(class_dir.parent)
        .decode_image()
        .resize(17, 15, rivet_mode),
    )
    expected = transforms.Resize((15, 17), interpolation=torch_mode)(
        Image.open(image_path).convert("RGB")
    )

    np.testing.assert_allclose(
        actual.astype(np.int16),
        np.asarray(expected, dtype=np.int16),
        rtol=0.0,
        atol=max_error,
    )


def test_crop_flip_and_pad_match_torchvision_exactly(tmp_path: Path) -> None:
    """Indexing-only operations must not introduce any pixel error."""
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image_path, _ = _write_test_image(class_dir)

    actual = _rivet_image(
        class_dir.parent,
        rivet.vision.scan_image_folder(class_dir.parent)
        .decode_image()
        .crop(2, 1, 8, 7)
        .vertical_flip()
        .pad(2, fill=37),
    )
    expected = functional.pad(
        functional.vflip(
            functional.crop(Image.open(image_path).convert("RGB"), 1, 2, 7, 8)
        ),
        2,
        fill=37,
    )

    np.testing.assert_array_equal(actual, np.asarray(expected))


@pytest.mark.parametrize("channels", [1, 3])
def test_grayscale_matches_torchvision(tmp_path: Path, channels: int) -> None:
    """Rust grayscale matches the torchvision PIL uint8 backend exactly."""
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image_path, _ = _write_test_image(class_dir)

    actual = _rivet_image(
        class_dir.parent,
        rivet.vision.scan_image_folder(class_dir.parent).decode_image().grayscale(channels),
    )
    expected = transforms.Grayscale(num_output_channels=channels)(
        Image.open(image_path).convert("RGB")
    )
    expected_array = np.asarray(expected)
    if channels == 1:
        expected_array = expected_array[:, :, np.newaxis]

    np.testing.assert_allclose(
        actual.astype(np.int16),
        expected_array.astype(np.int16),
        rtol=0.0,
        atol=0,
    )


@pytest.mark.parametrize(
    ("name", "argument", "torch_operation"),
    [
        ("invert", None, functional.invert),
        ("posterize", 4, functional.posterize),
        ("posterize", 0, functional.posterize),
        ("solarize", 122, functional.solarize),
        ("solarize", 0, functional.solarize),
        ("solarize", 128, functional.solarize),
        ("solarize", 255, functional.solarize),
        ("autocontrast", None, functional.autocontrast),
        ("equalize", None, functional.equalize),
    ],
)
def test_u8_color_operations_match_torchvision(
    tmp_path: Path, name: str, argument: int | None, torch_operation: object
) -> None:
    """Pixel-wise color operations use the same uint8 contract as torchvision."""
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image_path, _ = _write_test_image(class_dir)
    pipeline = rivet.vision.scan_image_folder(class_dir.parent).decode_image()
    actual = _rivet_image(
        class_dir.parent,
        getattr(pipeline, name)()
        if argument is None
        else getattr(pipeline, name)(argument),
    )
    image = Image.open(image_path).convert("RGB")
    expected = (
        torch_operation(image)  # type: ignore[operator]
        if argument is None
        else torch_operation(image, argument)  # type: ignore[operator]
    )

    np.testing.assert_allclose(
        actual.astype(np.int16),
        np.asarray(expected, dtype=np.int16),
        rtol=0.0,
        atol=0,
    )


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_fixed_rotate_matches_torchvision(tmp_path: Path, angle: int) -> None:
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image_path, _ = _write_test_image(class_dir)

    actual = _rivet_image(
        class_dir.parent,
        rivet.vision.scan_image_folder(class_dir.parent).decode_image().rotate(angle),
    )
    expected = functional.rotate(
        Image.open(image_path).convert("RGB"),
        angle,
        interpolation=InterpolationMode.NEAREST,
        expand=True,
    )

    np.testing.assert_array_equal(actual, np.asarray(expected))


def test_dtype_layout_and_asymmetric_padding_match_torchvision(tmp_path: Path) -> None:
    """Verify exported batch dtype/layout operations and four-side padding."""
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image_path, pixels = _write_test_image(class_dir)

    padded = _rivet_image(
        class_dir.parent,
        rivet.vision.scan_image_folder(class_dir.parent)
        .decode_image()
        .pad_with_sides(1, 2, 3, 4, fill=37),
    )
    expected_padded = functional.pad(
        Image.open(image_path).convert("RGB"), [1, 2, 3, 4], fill=37
    )
    np.testing.assert_array_equal(padded, np.asarray(expected_padded))

    converted = _rivet_image(
        class_dir.parent,
        rivet.vision.scan_image_folder(class_dir.parent)
        .decode_image()
        .convert_image_dtype("float32")
        .hwc_to_chw(),
    )
    expected_converted = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0
    np.testing.assert_allclose(
        converted, expected_converted.numpy(), rtol=0.0, atol=1e-7
    )


def test_configurable_random_ops_have_torchvision_comparable_degenerate_cases(
    tmp_path: Path,
) -> None:
    """Exported stochastic configuration can be constrained to deterministic output."""
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image_path, pixels = _write_test_image(class_dir)
    ratio = 13.0 / 11.0

    resized = _rivet_image(
        class_dir.parent,
        rivet.vision.scan_image_folder(class_dir.parent)
        .decode_image()
        .random_resized_crop_with_options(
            17, 15, scale=[1.0, 1.0], ratio=[ratio, ratio]
        ),
    )
    expected_resized = functional.resize(
        Image.open(image_path).convert("RGB"),
        [15, 17],
        interpolation=InterpolationMode.BILINEAR,
    )
    np.testing.assert_allclose(
        resized.astype(np.int16),
        np.asarray(expected_resized, dtype=np.int16),
        rtol=0.0,
        atol=1,
    )

    erased = _rivet_image(
        class_dir.parent,
        rivet.vision.scan_image_folder(class_dir.parent)
        .decode_image()
        .random_erasing(
            probability=1.0,
            scale=[1.0, 1.0],
            ratio=[ratio, ratio],
            value=23,
        ),
    )
    expected_erased = pixels  # torchvision preserves input when no rectangle fits
    np.testing.assert_array_equal(erased, expected_erased)


@pytest.mark.parametrize(
    "build",
    [
        lambda pipeline: pipeline.random_crop(13, 11),
        lambda pipeline: pipeline.random_horizontal_flip(probability=0.0),
        lambda pipeline: pipeline.random_grayscale(probability=0.0),
        lambda pipeline: pipeline.random_erasing(probability=0.0),
        lambda pipeline: pipeline.sharpness(1.0),
        lambda pipeline: pipeline.arbitrary_rotate(0.0, expand=False),
        lambda pipeline: pipeline.random_affine(0.0),
        lambda pipeline: pipeline.perspective(
            [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)],
            [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)],
        ),
        lambda pipeline: pipeline.random_perspective(probability=0.0),
        lambda pipeline: pipeline.elastic_transform(0.0, 1.0),
    ],
)
def test_identity_parameterizations_match_torchvision_identity(
    tmp_path: Path, build: object
) -> None:
    """Stochastic transforms expose PyTorch-equivalent deterministic limits."""
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    _, pixels = _write_test_image(class_dir)
    pipeline = rivet.vision.scan_image_folder(class_dir.parent).decode_image()
    actual = _rivet_image(class_dir.parent, build(pipeline))  # type: ignore[operator]

    np.testing.assert_array_equal(actual, pixels)


@pytest.mark.parametrize("size", [(8, 10), (6, 8), (10, 12)])
def test_center_crop_half_pixel_rounding_matches_torchvision(tmp_path, size):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    height, width = size
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path).decode_image().center_crop(width, height),
    )
    expected = functional.center_crop(Image.open(path).convert("RGB"), size)
    np.testing.assert_array_equal(actual, np.asarray(expected))


@pytest.mark.parametrize("shape", [(7, 9), (32, 32), (67, 71)])
@pytest.mark.parametrize("kind", ["random", "constant", "sparse"])
def test_equalize_histograms_match_torchvision(tmp_path, shape, kind):
    pixels = np.random.default_rng(19).integers(0, 256, (*shape, 3), dtype=np.uint8)
    if kind == "constant":
        pixels[:] = [17, 90, 255]
    elif kind == "sparse":
        pixels = (pixels % 3 * 100).astype(np.uint8)
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image = Image.fromarray(pixels)
    image.save(class_dir / "sample.png")
    actual = _rivet_image(
        tmp_path, rivet.vision.scan_image_folder(tmp_path).decode_image().equalize()
    )
    np.testing.assert_array_equal(actual, np.asarray(functional.equalize(image)))


@pytest.mark.parametrize("shape", [(3, 5), (23, 19), (11, 13)])
@pytest.mark.parametrize("mode", ["nearest", "bilinear", "bicubic", "lanczos3"])
def test_resize_exact_over_scales(tmp_path, shape, mode):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    height, width = shape
    expected_mode = {
        "nearest": InterpolationMode.NEAREST,
        "bilinear": InterpolationMode.BILINEAR,
        "bicubic": InterpolationMode.BICUBIC,
        "lanczos3": InterpolationMode.LANCZOS,
    }[mode]
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path).decode_image().resize(width, height, mode),
    )
    expected = functional.resize(
        Image.open(path).convert("RGB"), [height, width], expected_mode
    )
    np.testing.assert_array_equal(actual, np.asarray(expected))


def test_resize_scalar_size_and_max_size_matches_torchvision(tmp_path):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path = class_dir / "sample.png"
    pixels = np.fromfunction(
        lambda y, x, channel: (17 * y + 29 * x + 53 * channel) % 256,
        (4, 3, 3),
        dtype=int,
    ).astype(np.uint8)
    Image.fromarray(pixels, mode="RGB").save(path)
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path).decode_image().resize(8, max_size=9),
    )
    expected = functional.resize(Image.open(path).convert("RGB"), 8, max_size=9)
    assert actual.shape[:2] == (9, 7)
    np.testing.assert_array_equal(actual, np.asarray(expected))


def test_random_crop_padding_options_accept_torchvision_forms(tmp_path):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .random_crop(
            19,
            18,
            padding=(1, 2, 3, 4),
            pad_if_needed=True,
            fill=(10, 20, 30),
            padding_mode="constant",
        ),
    )
    assert actual.shape == (18, 19, 3)
    assert np.any(np.all(actual == [10, 20, 30], axis=-1))


@pytest.mark.parametrize(
    "name,factor",
    [
        ("brightness", 0.0),
        ("brightness", 0.3),
        ("brightness", 1.0),
        ("brightness", 1.7),
        ("contrast", 0.0),
        ("contrast", 0.3),
        ("contrast", 1.0),
        ("contrast", 1.7),
        ("hue", -0.5),
        ("hue", -0.17),
        ("hue", 0.0),
        ("hue", 0.23),
        ("hue", 0.5),
        ("sharpness", 0.0),
        ("sharpness", 0.3),
        ("sharpness", 1.0),
        ("sharpness", 2.0),
    ],
)
def test_color_factors_match_pillow(tmp_path, name, factor):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    pipeline = rivet.vision.scan_image_folder(tmp_path).decode_image()
    actual = _rivet_image(tmp_path, getattr(pipeline, name)(factor))
    expected = getattr(functional, "adjust_" + name)(
        Image.open(path).convert("RGB"), factor
    )
    np.testing.assert_array_equal(actual, np.asarray(expected))


@pytest.mark.parametrize("width,height", [(16, 18), (8, 18), (16, 8)])
def test_center_crop_zero_padding_matches_pillow(tmp_path, width, height):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path).decode_image().center_crop(width, height),
    )
    expected = functional.center_crop(Image.open(path).convert("RGB"), [height, width])
    np.testing.assert_array_equal(actual, np.asarray(expected))


@pytest.mark.parametrize("angle", [-37.0, 17.0, 90.0, 180.0, 270.0])
@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("mode", ["nearest", "bilinear", "bicubic"])
def test_arbitrary_rotate_matches_pillow(tmp_path, angle, expand, mode):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .arbitrary_rotate(angle, expand=expand, interpolation=mode, fill=37),
    )
    expected = functional.rotate(
        Image.open(path).convert("RGB"),
        angle,
        interpolation=getattr(InterpolationMode, mode.upper()),
        expand=expand,
        fill=37,
    )
    np.testing.assert_array_equal(actual, np.asarray(expected))


def test_channel_fill_and_custom_center_work_on_pipeline_and_compose(tmp_path):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    image = Image.open(path).convert("RGB")
    fill = [11, 73, 201]

    expected_pad = functional.pad(image, [2, 1, 1, 2], fill=fill)
    direct = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .pad_with_sides(2, 1, 1, 2, fill=fill),
    )
    composed = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path).compose(
            rivet.vision.Transform().decode_image().pad_with_sides(2, 1, 1, 2, fill=fill)
        ),
    )
    np.testing.assert_array_equal(direct, np.asarray(expected_pad))
    np.testing.assert_array_equal(composed, np.asarray(expected_pad))

    expected_rotate = functional.rotate(
        image, 27.0, expand=True, center=[2.0, 8.0], fill=fill
    )
    rotated = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .arbitrary_rotate(27.0, expand=True, center=[2.0, 8.0], fill=fill),
    )
    np.testing.assert_array_equal(rotated, np.asarray(expected_rotate))
    random_rotated = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path).compose(
            rivet.vision.Transform()
            .decode_image()
            .random_rotation([27.0, 27.0], expand=True, center=[2.0, 8.0], fill=fill)
        ),
    )
    np.testing.assert_array_equal(random_rotated, np.asarray(expected_rotate))


def test_random_affine_explicit_intervals_and_channel_fill_are_accepted(tmp_path):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    _write_test_image(class_dir)
    pipeline = (
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .random_affine(
            (-4.0, 9.0),
            shear_ranges=[-5.0, 7.0, -2.0, 8.0],
            fill=[10, 20, 30],
            interpolation="bilinear",
        )
    )
    actual = _rivet_image(tmp_path, pipeline)
    assert actual.shape == (11, 13, 3)
    with pytest.raises(ValueError, match="either shear or shear_ranges"):
        rivet.vision.scan_image_folder(tmp_path).decode_image().random_affine(
            5.0, shear=[2.0, 3.0], shear_ranges=[-5.0, 7.0]
        )
    assert _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path).decode_image().random_affine(0.0, shear=4.0),
    ).shape == (11, 13, 3)
    with pytest.raises(ValueError, match="shear must be non-negative"):
        rivet.vision.scan_image_folder(tmp_path).decode_image().random_affine(0.0, shear=-1.0)


@pytest.mark.parametrize("mode", ["nearest", "bilinear", "bicubic"])
def test_perspective_nonidentity_matches_pillow(tmp_path, mode):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    start = [(0, 0), (12, 0), (12, 10), (0, 10)]
    end = [(1, 1), (10, 2), (11, 9), (2, 8)]
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .perspective(start, end, interpolation=mode, fill=37),
    )
    expected = functional.perspective(
        Image.open(path).convert("RGB"),
        start,
        end,
        interpolation=getattr(InterpolationMode, mode.upper()),
        fill=37,
    )
    np.testing.assert_array_equal(actual, np.asarray(expected))


@pytest.mark.parametrize("sigma,kernel", [(0.5, 3), (1.0, 5), (2.0, 7)])
def test_gaussian_blur_matches_torchvision(tmp_path, sigma, kernel):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .gaussian_blur(sigma, kernel_size=kernel),
    )
    expected = functional.gaussian_blur(Image.open(path).convert("RGB"), kernel, sigma)
    np.testing.assert_allclose(
        actual.astype(np.int16), np.asarray(expected).astype(np.int16), atol=1, rtol=0
    )


def test_blur_pipeline_accepts_scalar_and_rectangular_parameters(tmp_path):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .gaussian_blur(iter([0.45, 1.2]), kernel_size=iter([3, 5])),
    )
    expected = functional.gaussian_blur(
        Image.open(path).convert("RGB"), [3, 5], [0.45, 1.2]
    )
    np.testing.assert_allclose(
        actual.astype(np.int16), np.asarray(expected).astype(np.int16), atol=1, rtol=0
    )
    random_actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .random_gaussian_blur(iter([3, 5]), sigma=0.45),
    )
    random_expected = functional.gaussian_blur(
        Image.open(path).convert("RGB"), [3, 5], 0.45
    )
    np.testing.assert_allclose(
        random_actual.astype(np.int16),
        np.asarray(random_expected).astype(np.int16),
        atol=1,
        rtol=0,
    )


def test_pipeline_random_erasing_accepts_channel_values(tmp_path):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    _, pixels = _write_test_image(class_dir)
    values = iter([12.0, 100.0, 225.0])
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .random_erasing(
            probability=1.0,
            scale=[0.25, 0.25],
            ratio=[1.0, 1.0],
            value=values,
        ),
    )
    assert np.any(np.all(actual == [12, 100, 225], axis=-1))
    assert actual.shape == pixels.shape


@pytest.mark.parametrize("mode", ["constant", "edge", "reflect", "symmetric"])
@pytest.mark.parametrize("padding", [(1, 2, 3, 4), (19, 14, 17, 13)])
def test_padding_modes_match_torchvision(tmp_path, mode, padding):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .pad_with_sides(*padding, fill=37, padding_mode=mode),
    )
    expected = functional.pad(
        Image.open(path).convert("RGB"), list(padding), fill=37, padding_mode=mode
    )
    np.testing.assert_array_equal(actual, np.asarray(expected))


def test_crop_beyond_image_zero_pads(tmp_path):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path, rivet.vision.scan_image_folder(tmp_path).decode_image().crop(10, 9, 8, 7)
    )
    expected = functional.crop(Image.open(path).convert("RGB"), 9, 10, 7, 8)
    np.testing.assert_array_equal(actual, np.asarray(expected))


@pytest.mark.parametrize("mode", ["nearest", "bilinear", "bicubic"])
def test_fixed_scale_affine_matches_torchvision(tmp_path, mode):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .random_affine(0.0, scale=[0.75, 0.75], interpolation=mode, fill=37),
    )
    expected = functional.affine(
        Image.open(path).convert("RGB"),
        0.0,
        [0, 0],
        0.75,
        [0.0, 0.0],
        interpolation=getattr(InterpolationMode, mode.upper()),
        fill=37,
    )
    np.testing.assert_array_equal(actual, np.asarray(expected))


def test_float_to_u8_conversion_matches_torchvision(tmp_path):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    _, pixels = _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .normalize([0.0] * 3, [2.0] * 3)
        .convert_image_dtype("uint8"),
    )
    normalized = torch.from_numpy(pixels).float() / 255.0 / 2.0
    np.testing.assert_array_equal(
        actual, functional.convert_image_dtype(normalized, torch.uint8).numpy()
    )


def test_random_grayscale_default_preserves_rgb_channels(tmp_path):
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    path, _ = _write_test_image(class_dir)
    actual = _rivet_image(
        tmp_path, rivet.vision.scan_image_folder(tmp_path).decode_image().random_grayscale(1.0)
    )
    expected = transforms.RandomGrayscale(p=1.0)(Image.open(path).convert("RGB"))
    np.testing.assert_array_equal(actual, np.asarray(expected))


@pytest.mark.parametrize(
    "source_size,target_size",
    [((3, 7), (9, 17)), ((1, 1), (4, 8)), ((7, 9), (1, 1)), ((19, 31), (3, 5))],
)
@pytest.mark.parametrize("mode", ["nearest", "bilinear", "bicubic", "lanczos3"])
def test_resize_random_pixels_and_degenerate_axes(
    tmp_path, source_size, target_size, mode
):
    pixels = np.random.default_rng(7).integers(
        0, 256, (*source_size, 3), dtype=np.uint8
    )
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image = Image.fromarray(pixels)
    image.save(class_dir / "sample.png")
    actual = _rivet_image(
        tmp_path,
        rivet.vision.scan_image_folder(tmp_path)
        .decode_image()
        .resize(target_size[1], target_size[0], mode),
    )
    interpolation = (
        InterpolationMode.LANCZOS
        if mode == "lanczos3"
        else getattr(InterpolationMode, mode.upper())
    )
    expected = functional.resize(image, list(target_size), interpolation)
    np.testing.assert_array_equal(actual, np.asarray(expected))


@pytest.mark.parametrize("factor", [-0.5, -0.23, 0.0, 0.19, 0.5])
def test_hue_random_rgb_matches_pillow(tmp_path, factor):
    pixels = np.random.default_rng(137).integers(0, 256, (64, 67, 3), dtype=np.uint8)
    class_dir = tmp_path / "class"
    class_dir.mkdir()
    image = Image.fromarray(pixels)
    image.save(class_dir / "sample.png")
    actual = _rivet_image(
        tmp_path, rivet.vision.scan_image_folder(tmp_path).decode_image().hue(factor)
    )
    np.testing.assert_array_equal(
        actual, np.asarray(functional.adjust_hue(image, factor))
    )
