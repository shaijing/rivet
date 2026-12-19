"""Lazy image pipeline construction and execution."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from ._rivet import ImageOptimizationOptions, _ImagePipeline
from ._transforms import Transform
from ._utils import (
    _crop_pad_side_ranges,
    _normalize_compression_quality,
    _normalize_fill,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._loader import DataLoader


class Pipeline:
    """Lazy image input pipeline."""

    def __init__(self, inner: _ImagePipeline, *, as_numpy: bool = True) -> None:
        self._inner = inner
        self.as_numpy = as_numpy

    def decode_image(self) -> Pipeline:
        return Pipeline(self._inner.decode_image(), as_numpy=self.as_numpy)

    def resize(
        self,
        width: int,
        height: int | None = None,
        interpolation: str = "bilinear",
        *,
        max_size: int | None = None,
    ) -> Pipeline:
        """Resize to explicit width/height, or set the short edge to ``width``.

        With no height, preserve aspect ratio; ``max_size`` optionally caps
        the long edge and must exceed the requested short edge."""
        return Pipeline(
            self._inner.resize(width, height, interpolation, max_size),
            as_numpy=self.as_numpy,
        )

    def crop(self, x: int, y: int, width: int, height: int) -> Pipeline:
        return Pipeline(self._inner.crop(x, y, width, height), as_numpy=self.as_numpy)

    def five_crop(self, width: int, height: int) -> Pipeline:
        """Expand each image into top-left, top-right, bottom-left, bottom-right,
        and center crops. ``batch(B)`` yields ``B * 5`` views and repeated labels.
        """
        return Pipeline(self._inner.five_crop(width, height), as_numpy=self.as_numpy)

    def ten_crop(
        self, width: int, height: int, *, vertical_flip: bool = False
    ) -> Pipeline:
        """Emit five original crops followed by five crops of the flipped image.

        The flip is horizontal by default. ``batch(B)`` yields ``B * 10`` views.
        """
        return Pipeline(
            self._inner.ten_crop(width, height, vertical_flip), as_numpy=self.as_numpy
        )

    def random_scale(
        self,
        scale_range: tuple[float, float] | dict[str, tuple[float, float]] = (-0.1, 0.1),
        interpolation: str = "bilinear",
    ) -> Pipeline:
        """Resize by 1 + a sampled adjustment. A tuple shares one draw across axes.

        A dictionary with x and y ranges samples the axes independently.
        Output axes are rounded down and kept at least one pixel.
        """
        if isinstance(scale_range, dict):
            if set(scale_range) != {"x", "y"}:
                raise ValueError("RandomScale requires both x and y ranges")
            x, y = scale_range["x"], scale_range["y"]
        else:
            x, y = scale_range, None
        return Pipeline(
            self._inner.random_scale(x, y, interpolation), as_numpy=self.as_numpy
        )

    def longest_max_size(
        self,
        max_size: int | Iterable[int] | None = None,
        *,
        max_size_hw: tuple[int | None, int | None] | None = None,
        interpolation: str = "bilinear",
    ) -> Pipeline:
        """Resize uint8 HWC RGB proportionally to the given bounds.

        Supply a longest side (or seeded choices), or (height, width) limits.
        None leaves one axis unconstrained. The limiting axis is reached when
        upscaling or downscaling. Structured masks use nearest sampling.
        """
        sizes = (
            None
            if max_size is None
            else ([max_size] if isinstance(max_size, int) else list(max_size))
        )
        inner = self._inner.longest_max_size(
            sizes, max_size_hw=max_size_hw, interpolation=interpolation
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def pad_if_needed(
        self,
        min_height: int | None = None,
        min_width: int | None = None,
        *,
        pad_height_divisor: int | None = None,
        pad_width_divisor: int | None = None,
        position: str = "center",
        padding_mode: str = "constant",
        fill: float | Iterable[float] = 0,
        fill_mask: int = 0,
    ) -> Pipeline:
        """Pad each axis to its minimum, then round up to its divisor.

        Position may be center, a corner such as bottom_right, or random.
        An unconstrained axis keeps its original length. Structured masks
        use fill_mask for constant padding.
        """
        inner = self._inner.pad_if_needed(
            min_height,
            min_width,
            pad_height_divisor=pad_height_divisor,
            pad_width_divisor=pad_width_divisor,
            position=position,
            padding_mode=padding_mode,
            fill=_normalize_fill(fill),
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def random_crop_from_borders(
        self,
        crop_left: float = 0.1,
        crop_right: float = 0.1,
        crop_top: float = 0.1,
        crop_bottom: float = 0.1,
    ) -> Pipeline:
        """Remove random border strips up to the given fractions of each axis.

        Output dimensions may vary by sample. At least one pixel is kept
        on each axis. Structured composition crops image and annotations.
        """
        inner = self._inner.random_crop_from_borders(
            crop_left, crop_right, crop_top, crop_bottom
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def crop_and_pad(
        self,
        *,
        px: int | Iterable[int | tuple[int, int]] | None = None,
        percent: float | Iterable[float | tuple[float, float]] | None = None,
        px_choices: Iterable[int] | None = None,
        percent_choices: Iterable[float] | None = None,
        keep_size: bool = True,
        sample_independently: bool = True,
        padding_mode: str = "constant",
        fill: float | Iterable[float] = 0,
        fill_mask: int = 0,
        interpolation: str = "bilinear",
    ) -> Pipeline:
        """Crop negative amounts, pad positive amounts, then optionally resize.

        Set exactly one amount source. Two entries specify vertical and
        horizontal amounts; four specify top, right, bottom, left. Nested
        pairs are inclusive ranges for pixels and continuous for fractions.
        With keep_size, uint8 RGB is required and masks resize by nearest neighbor.
        """
        inner = self._inner.crop_and_pad(
            _crop_pad_side_ranges(px),
            _crop_pad_side_ranges(percent),
            None if px_choices is None else list(px_choices),
            None if percent_choices is None else list(percent_choices),
            keep_size=keep_size,
            sample_independently=sample_independently,
            padding_mode=padding_mode,
            fill=_normalize_fill(fill),
            fill_mask=fill_mask,
            interpolation=interpolation,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def center_crop(self, width: int, height: int) -> Pipeline:
        return Pipeline(self._inner.center_crop(width, height), as_numpy=self.as_numpy)

    def pad(
        self,
        padding: int,
        fill: float | Iterable[float] = 0.0,
        padding_mode: str = "constant",
    ) -> Pipeline:
        return Pipeline(
            self._inner.pad(padding, _normalize_fill(fill), padding_mode),
            as_numpy=self.as_numpy,
        )

    def pad_with_sides(
        self,
        left: int,
        top: int,
        right: int,
        bottom: int,
        fill: float | Iterable[float] = 0.0,
        padding_mode: str = "constant",
    ) -> Pipeline:
        return Pipeline(
            self._inner.pad_with_sides(
                left, top, right, bottom, _normalize_fill(fill), padding_mode
            ),
            as_numpy=self.as_numpy,
        )

    def auto_augment(
        self, policy: str = "imagenet", interpolation: str = "nearest", fill: int = 0
    ) -> Pipeline:
        return Pipeline(
            self._inner.auto_augment(policy, interpolation, fill),
            as_numpy=self.as_numpy,
        )

    def rand_augment(
        self,
        num_ops: int = 2,
        magnitude: int = 9,
        num_magnitude_bins: int = 31,
        interpolation: str = "nearest",
        fill: int = 0,
    ) -> Pipeline:
        return Pipeline(
            self._inner.rand_augment(
                num_ops, magnitude, num_magnitude_bins, interpolation, fill
            ),
            as_numpy=self.as_numpy,
        )

    def trivial_augment_wide(
        self,
        num_magnitude_bins: int = 31,
        interpolation: str = "nearest",
        fill: int = 0,
    ) -> Pipeline:
        return Pipeline(
            self._inner.trivial_augment_wide(num_magnitude_bins, interpolation, fill),
            as_numpy=self.as_numpy,
        )

    def augmix(
        self,
        severity: int = 3,
        mixture_width: int = 3,
        chain_depth: int = -1,
        alpha: float = 1.0,
        all_ops: bool = True,
        interpolation: str = "bilinear",
        fill: int = 0,
    ) -> Pipeline:
        return Pipeline(
            self._inner.augmix(
                severity,
                mixture_width,
                chain_depth,
                alpha,
                all_ops,
                interpolation,
                fill,
            ),
            as_numpy=self.as_numpy,
        )

    def to_tensor(self) -> Pipeline:
        """Convert decoded HWC pixels to float32 CHW, scaling uint8 by 255."""
        return Pipeline(self._inner.to_tensor(), as_numpy=self.as_numpy)

    def pil_to_tensor(self) -> Pipeline:
        """Convert decoded HWC pixels to CHW without changing dtype/range."""
        return Pipeline(self._inner.pil_to_tensor(), as_numpy=self.as_numpy)

    def linear_transform(
        self, matrix: Iterable[Iterable[float]], mean: Iterable[float]
    ) -> Pipeline:
        return Pipeline(
            self._inner.linear_transform([list(row) for row in matrix], list(mean)),
            as_numpy=self.as_numpy,
        )

    def saturation(self, factor: float) -> Pipeline:
        return Pipeline(self._inner.saturation(factor), as_numpy=self.as_numpy)

    def gamma(self, gamma: float, gain: float = 1.0) -> Pipeline:
        return Pipeline(self._inner.gamma(gamma, gain), as_numpy=self.as_numpy)

    def affine(
        self,
        angle: float,
        translate: Iterable[float] | None = None,
        scale: float = 1.0,
        shear: float | Iterable[float] | None = None,
        interpolation: str = "nearest",
        fill: int | Iterable[int] = 0,
        center: Iterable[float] | None = None,
    ) -> Pipeline:
        return Pipeline(
            self._inner.affine(
                angle,
                None if translate is None else list(translate),
                scale,
                None
                if shear is None
                else (
                    [float(shear), 0.0]
                    if isinstance(shear, (int, float))
                    else list(shear)
                ),
                interpolation,
                _normalize_fill(fill),
                None if center is None else list(center),
            ),
            as_numpy=self.as_numpy,
        )

    def erase(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        value: float | Iterable[float] = 0.0,
    ) -> Pipeline:
        values = [float(value)] if isinstance(value, (int, float)) else list(value)
        return Pipeline(
            self._inner.erase(x, y, width, height, values), as_numpy=self.as_numpy
        )

    def resized_crop(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        out_width: int,
        out_height: int,
        interpolation: str = "bilinear",
    ) -> Pipeline:
        return Pipeline(
            self._inner.resized_crop(
                x, y, width, height, out_width, out_height, interpolation
            ),
            as_numpy=self.as_numpy,
        )

    def random_rotation(
        self,
        degrees: float | Iterable[float],
        interpolation: str = "nearest",
        expand: bool = False,
        fill: int | Iterable[int] = 0,
        center: Iterable[float] | None = None,
    ) -> Pipeline:
        if isinstance(degrees, (int, float)):
            if degrees < 0:
                raise ValueError("degrees must be non-negative")
            degrees = [-float(degrees), float(degrees)]
        return Pipeline(
            self._inner.random_rotation(
                list(degrees),
                interpolation,
                expand,
                _normalize_fill(fill),
                None if center is None else list(center),
            ),
            as_numpy=self.as_numpy,
        )

    def random_gaussian_blur(
        self,
        kernel_size: int | Iterable[int],
        sigma: float | Iterable[float] | None = None,
    ) -> Pipeline:
        """Blur with a scalar or (width, height) kernel.

        Sigma is a fixed scalar or [min, max] interval. One sampled sigma
        is shared by both axes; the pair does not specify axis sigmas."""
        return Pipeline(
            self._inner.random_gaussian_blur(
                kernel_size if isinstance(kernel_size, int) else list(kernel_size),
                sigma
                if sigma is None or isinstance(sigma, (int, float))
                else list(sigma),
            ),
            as_numpy=self.as_numpy,
        )

    def random_vertical_flip(self, probability: float = 0.5) -> Pipeline:
        return Pipeline(
            self._inner.random_vertical_flip(probability), as_numpy=self.as_numpy
        )

    def random_invert(self, probability: float = 0.5) -> Pipeline:
        return Pipeline(self._inner.random_invert(probability), as_numpy=self.as_numpy)

    def random_posterize(self, bits: int, probability: float = 0.5) -> Pipeline:
        return Pipeline(
            self._inner.random_posterize(bits, probability), as_numpy=self.as_numpy
        )

    def random_solarize(self, threshold: int, probability: float = 0.5) -> Pipeline:
        return Pipeline(
            self._inner.random_solarize(threshold, probability), as_numpy=self.as_numpy
        )

    def random_adjust_sharpness(
        self, factor: float, probability: float = 0.5
    ) -> Pipeline:
        return Pipeline(
            self._inner.random_adjust_sharpness(factor, probability),
            as_numpy=self.as_numpy,
        )

    def random_autocontrast(self, probability: float = 0.5) -> Pipeline:
        return Pipeline(
            self._inner.random_autocontrast(probability), as_numpy=self.as_numpy
        )

    def random_equalize(self, probability: float = 0.5) -> Pipeline:
        return Pipeline(
            self._inner.random_equalize(probability), as_numpy=self.as_numpy
        )

    def horizontal_flip(self) -> Pipeline:
        return Pipeline(self._inner.horizontal_flip(), as_numpy=self.as_numpy)

    def vertical_flip(self) -> Pipeline:
        return Pipeline(self._inner.vertical_flip(), as_numpy=self.as_numpy)

    def random_crop(
        self,
        width: int,
        height: int,
        padding: int | Sequence[int] = 0,
        *,
        pad_if_needed: bool = False,
        fill: float | Sequence[float] = 0,
        padding_mode: str = "constant",
    ) -> Pipeline:
        """Pad each image, then sample a ``width`` x ``height`` crop.

        Padding accepts one integer, a horizontal/vertical pair, or four
        left/top/right/bottom values. ``pad_if_needed`` adds padding after the
        explicit padding. Modes are constant, edge, reflect, and symmetric;
        constant fill accepts a scalar or RGB channel sequence.

        Stochastic ops are seeded by the pipeline seed: when the pipeline
        shuffles (``.shuffle(seed)``), the same seed reproduces the same
        sample order *and* the same augmentations at any worker count; use
        ``.epoch(epoch)`` for a fresh augmentation stream per epoch. Without
        a shuffle the augmentations are still deterministic.
        Requires decoded uint8 HWC input.
        """
        return Pipeline(
            self._inner.random_crop(
                width, height, padding, pad_if_needed, fill, padding_mode
            ),
            as_numpy=self.as_numpy,
        )

    def random_sized_crop(
        self,
        min_max_height: tuple[int, int],
        size: tuple[int, int],
        w2h_ratio: float = 1.0,
        interpolation: str = "bilinear",
    ) -> Pipeline:
        """Sample a fitting crop height and resize to (height, width).

        The width is floor(height * w2h_ratio), with a minimum of one.
        The crop height range is inclusive. Image input is uint8 HWC RGB.
        Structured composition also supports CHW and resizes masks with
        nearest-neighbor sampling.
        """
        inner = self._inner.random_sized_crop(
            min_max_height, size, w2h_ratio, interpolation
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def random_resized_crop(self, width: int, height: int) -> Pipeline:
        return Pipeline(
            self._inner.random_resized_crop(width, height), as_numpy=self.as_numpy
        )

    def random_resized_crop_with_options(
        self,
        width: int,
        height: int,
        scale: Iterable[float] | None = None,
        ratio: Iterable[float] | None = None,
        interpolation: str = "bilinear",
    ) -> Pipeline:
        return Pipeline(
            self._inner.random_resized_crop_with_options(
                width,
                height,
                None if scale is None else list(scale),
                None if ratio is None else list(ratio),
                interpolation,
            ),
            as_numpy=self.as_numpy,
        )

    def random_horizontal_flip(self, probability: float = 0.5) -> Pipeline:
        """Randomly flip each image horizontally with `probability`
        (one draw per sample from the pipeline seed, see `random_crop`).
        Requires decoded uint8 HWC input.
        """
        return Pipeline(
            self._inner.random_horizontal_flip(probability),
            as_numpy=self.as_numpy,
        )

    def brightness(self, value: float) -> Pipeline:
        """Adjust brightness by a nonnegative factor (1 is identity)."""
        return Pipeline(self._inner.brightness(value), as_numpy=self.as_numpy)

    def contrast(self, value: float) -> Pipeline:
        return Pipeline(self._inner.contrast(value), as_numpy=self.as_numpy)

    def color_jitter(
        self,
        brightness: float = 0.0,
        contrast: float = 0.0,
        hue: float = 0.0,
        saturation: float = 0.0,
    ) -> Pipeline:
        return Pipeline(
            self._inner.color_jitter(brightness, contrast, hue, saturation),
            as_numpy=self.as_numpy,
        )

    def lambda_transform(
        self,
        image=None,
        *,
        mask=None,
        bboxes=None,
        keypoints=None,
        labels=None,
        probability: float = 1.0,
    ) -> Pipeline:
        """Apply optional per-target callbacks at this position in the transform.

        Callbacks receive a read-only NumPy array and a shared per-sample
        seed keyword. Return an array with the same shape and dtype.
        Calls may run on loader workers. Use the seed for reproducible sampling.
        """
        inner = self._inner.lambda_transform(
            image, mask, bboxes, keypoints, labels, probability
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def compose(self, sequence: Transform) -> Pipeline:
        return Pipeline(self._inner.compose(sequence._inner), as_numpy=self.as_numpy)

    def random_apply(self, probability: float, sequence: Transform) -> Pipeline:
        return Pipeline(
            self._inner.random_apply(probability, sequence._inner),
            as_numpy=self.as_numpy,
        )

    def random_choice(
        self, choices: Iterable[Transform], p: Iterable[float] | None = None
    ) -> Pipeline:
        """Choose one branch per image; ``p`` contains relative nonnegative weights.

        Omit ``p`` for the existing uniform sampler. Provided weights must have
        a finite positive sum and are normalized before sampling.
        """
        return Pipeline(
            self._inner.random_choice(
                [choice._inner for choice in choices], None if p is None else list(p)
            ),
            as_numpy=self.as_numpy,
        )

    def random_order(self, sequence: Transform) -> Pipeline:
        return Pipeline(
            self._inner.random_order(sequence._inner),
            as_numpy=self.as_numpy,
        )

    def invert(self) -> Pipeline:
        return Pipeline(self._inner.invert(), as_numpy=self.as_numpy)

    def posterize(self, bits: int) -> Pipeline:
        return Pipeline(self._inner.posterize(bits), as_numpy=self.as_numpy)

    def solarize(self, threshold: int) -> Pipeline:
        return Pipeline(self._inner.solarize(threshold), as_numpy=self.as_numpy)

    def autocontrast(self) -> Pipeline:
        return Pipeline(self._inner.autocontrast(), as_numpy=self.as_numpy)

    def equalize(self) -> Pipeline:
        return Pipeline(self._inner.equalize(), as_numpy=self.as_numpy)

    def sharpness(self, amount: float) -> Pipeline:
        return Pipeline(self._inner.sharpness(amount), as_numpy=self.as_numpy)

    def gaussian_blur(
        self,
        sigma: float | Iterable[float],
        kernel_size: int | Iterable[int] | None = None,
    ) -> Pipeline:
        """Blur with scalar or (x, y) sigma and (width, height) kernel size.

        Omitting kernel size retains Rivet's sigma-derived kernel convenience;
        sigma zero acts as identity on that axis."""
        return Pipeline(
            self._inner.gaussian_blur(
                sigma if isinstance(sigma, (int, float)) else list(sigma),
                kernel_size
                if kernel_size is None or isinstance(kernel_size, int)
                else list(kernel_size),
            ),
            as_numpy=self.as_numpy,
        )

    def hue(self, factor: float) -> Pipeline:
        """Shift HSV hue by a factor in [-0.5, 0.5]."""
        return Pipeline(self._inner.hue(factor), as_numpy=self.as_numpy)

    def grayscale(self, num_output_channels: int = 1) -> Pipeline:
        return Pipeline(
            self._inner.grayscale(num_output_channels), as_numpy=self.as_numpy
        )

    def random_grayscale(
        self, probability: float = 0.1, num_output_channels: int = 3
    ) -> Pipeline:
        return Pipeline(
            self._inner.random_grayscale(probability, num_output_channels),
            as_numpy=self.as_numpy,
        )

    def random_erasing(
        self,
        probability: float = 0.5,
        *,
        scale: Iterable[float] | None = None,
        ratio: Iterable[float] | None = None,
        value: float | Iterable[float] | str = 0.0,
    ) -> Pipeline:
        """Randomly erase a rectangle with scalar, channel, or ``"random"`` fill.

        Random fill uses independent standard-normal values. Float32 preserves
        fill values; uint8 conversion truncates and wraps modulo 256."""
        return self.random_erasing_with_options(probability, scale, ratio, value)

    def random_erasing_with_options(
        self,
        probability: float = 0.5,
        scale: Iterable[float] | None = None,
        ratio: Iterable[float] | None = None,
        value: float | Iterable[float] | str = 0.0,
    ) -> Pipeline:
        return Pipeline(
            self._inner.random_erasing_with_options(
                probability,
                None if scale is None else list(scale),
                None if ratio is None else list(ratio),
                value if isinstance(value, (int, float, str)) else list(value),
            ),
            as_numpy=self.as_numpy,
        )

    def annotation_artifacts(
        self,
        element_types: Iterable[str] = (
            "text",
            "rectangle",
            "arrow",
            "line",
            "callout",
        ),
        element_probabilities: Iterable[float] | None = None,
        *,
        count_range: tuple[int, int] = (1, 3),
        thickness_range: tuple[int, int] = (1, 3),
        corner_prob: float = 0.6,
        black_white_prob: float = 0.85,
    ) -> Pipeline:
        """Draw seeded synthetic markup on uint8 or normalized float32 HWC.

        Elements include bitmap text, rectangles, arrows, guide lines, and
        zoom callouts. Sampling uses image dimensions. Structured labels,
        boxes, keypoints, and masks keep their original values.
        """
        types = list(element_types)
        weights = (
            (
                [0.35, 0.2, 0.2, 0.15, 0.1]
                if types == ["text", "rectangle", "arrow", "line", "callout"]
                else [1.0] * len(types)
            )
            if element_probabilities is None
            else list(element_probabilities)
        )
        inner = self._inner.annotation_artifacts(
            types,
            weights,
            count_range=count_range,
            thickness_range=thickness_range,
            corner_prob=corner_prob,
            black_white_prob=black_white_prob,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def fda(
        self, references: Iterable[NDArray], beta_range: tuple[float, float] = (0, 0.1)
    ) -> Pipeline:
        """Transfer low-frequency amplitudes while retaining the source phase.

        Seeded references are resized to the input size. Accepts uint8 or
        normalized float32 HWC with matching reference channels. Beta in
        [0, 0.5] controls the frequency window; zero keeps the input.
        """
        return Pipeline(
            self._inner.fda(list(references), beta_range), as_numpy=self.as_numpy
        )

    def pixel_distribution_adaptation(
        self,
        references: Iterable[NDArray],
        blend_range: tuple[float, float] = (0.25, 1.0),
        transform_type: str = "pca",
    ) -> Pipeline:
        """Transfer color statistics from a seeded reference image.

        Accepts uint8 or normalized float32 HWC grayscale or RGB. Modes are
        pca, standard (mean and spread), and minmax. Constant source axes
        use the target center or minimum. Output is blended and clipped.
        """
        inner = self._inner.pixel_distribution_adaptation(
            list(references), blend_range, transform_type
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def histogram_matching(
        self,
        references: Iterable[NDArray],
        blend_range: tuple[float, float] = (0.5, 1.0),
    ) -> Pipeline:
        """Match channel histograms to a seeded choice of decoded NumPy references.

        References are HW or HWC uint8 or normalized float32 arrays. Their
        channel counts must match the HWC input. A blend of zero is identity.
        Float32 histogram matching uses 1024 intensity bins.
        """
        return Pipeline(
            self._inner.histogram_matching(list(references), blend_range),
            as_numpy=self.as_numpy,
        )

    def water_refraction(
        self,
        amplitude_range: tuple[float, float] = (0.01, 0.05),
        wavelength_range: tuple[float, float] = (0.05, 0.2),
        num_waves_range: tuple[int, int] = (3, 7),
        *,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline:
        """Warp uint8 HWC or CHW with superposed sine waves.

        Amplitude and wavelength are relative to the shorter side. The
        summed displacement is bounded to keep the map invertible. Zero
        amplitude is identity, and out-of-bounds samples use constant fill.
        """
        inner = self._inner.water_refraction(
            amplitude_range,
            wavelength_range,
            num_waves_range,
            interpolation=interpolation,
            fill=fill,
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def random_grid_shuffle(self, grid: tuple[int, int] = (3, 3)) -> Pipeline:
        """Shuffle equally sized cells of a (rows, columns) grid.

        Preserves uint8 or float32 HWC or CHW and the original dimensions.
        Masks and keypoints use the same permutation. Boxes spanning
        multiple cells enclose all surviving fragments as one instance.
        """
        return Pipeline(self._inner.random_grid_shuffle(grid), as_numpy=self.as_numpy)

    def pixel_spread(
        self,
        radius: int = 2,
        *,
        padding_mode: str = "reflect",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline:
        """Sample each output pixel from a seeded square neighborhood.

        Supports uint8 HWC or CHW and radius zero for identity. Images
        and masks use the same integer map. A keypoint uses the closest
        output pixel sampling its source, or stays put if none does.
        """
        inner = self._inner.pixel_spread(
            radius, padding_mode=padding_mode, fill=fill, fill_mask=fill_mask
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def thin_plate_spline(
        self,
        scale_range: tuple[float, float] = (0.2, 0.4),
        num_control_points: int = 4,
        *,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline:
        """Apply a smooth seeded spline warp to uint8 HWC or CHW.

        Control points per axis are in [2, 12]. Normalized displacements
        are reduced when necessary to prevent foldover. Degenerate axes
        keep the input. Masks use nearest sampling and keypoints invert
        the same spline used for image sampling.
        """
        inner = self._inner.thin_plate_spline(
            scale_range,
            num_control_points,
            interpolation=interpolation,
            fill=fill,
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def grid_elastic_deform(
        self,
        num_grid_xy: tuple[int, int],
        magnitude: int,
        *,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline:
        """Warp uint8 HWC or CHW with a fixed-boundary elastic control grid.

        Grid counts are in X, Y order. Magnitude is the maximum displacement
        in pixels; the triangle foldover guard can reduce it. Zero is identity.
        Structured masks and keypoints use the same control grid.
        """
        inner = self._inner.grid_elastic_deform(
            num_grid_xy,
            magnitude,
            interpolation=interpolation,
            fill=fill,
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def piecewise_affine(
        self,
        scale_range: tuple[float, float] = (0.03, 0.05),
        nb_rows_range: tuple[int, int] = (4, 4),
        nb_cols_range: tuple[int, int] = (4, 4),
        *,
        absolute_scale: bool = False,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline:
        """Warp uint8 images with a seeded triangulated control grid.

        Scale is relative to each axis or measured in pixels. Jitter is capped
        at one fifth of a grid cell per axis to prevent folded triangles.
        Structured masks use nearest sampling and keypoints use the inverse
        of the same triangle mapping.
        """
        inner = self._inner.piecewise_affine(
            scale_range,
            nb_rows_range,
            nb_cols_range,
            absolute_scale=absolute_scale,
            interpolation=interpolation,
            fill=fill,
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def grid_distortion(
        self,
        num_steps: int = 5,
        distort_range: tuple[float, float] = (-0.3, 0.3),
        *,
        normalized: bool = True,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline:
        """Apply seeded piecewise-linear distortion to uint8 HWC or CHW.

        Draw cell lengths using factors 1 + adjustment on each axis.
        Normalization anchors the first and last pixel centers. Masks use
        nearest sampling, and boxes bound their visible output pixels.
        """
        inner = self._inner.grid_distortion(
            num_steps,
            distort_range,
            normalized=normalized,
            interpolation=interpolation,
            fill=fill,
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def optical_distortion(
        self,
        distort_range: tuple[float, float] = (-0.05, 0.05),
        mode: str = "camera",
        *,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline:
        """Apply a seeded uint8 radial warp in HWC or CHW layout.

        Camera uses cubic and quintic radial terms (coefficient -0.12 to 1).
        Fisheye uses the cubic term (-0.3 to 1). Masks use nearest sampling,
        and boxes bound visible output pixel centers.
        """
        inner = self._inner.optical_distortion(
            distort_range,
            mode,
            interpolation=interpolation,
            fill=fill,
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def superpixels(
        self,
        p_replace_range: tuple[float, float] = (0.1, 0.3),
        n_segments_range: tuple[int, int] = (15, 120),
        max_size: int | None = 128,
    ) -> Pipeline:
        """Replace sampled connected color-and-position clusters by their means.

        Accepts uint8 or normalized float32 HWC grayscale or RGB. max_size
        caps the segmentation resolution. Means use original-resolution
        pixels, and pixels outside selected regions retain their values.
        """
        inner = self._inner.superpixels(p_replace_range, n_segments_range, max_size)
        return Pipeline(inner, as_numpy=self.as_numpy)

    def morphological(
        self, scale: int | tuple[int, int] = (2, 3), operation: str = "dilation"
    ) -> Pipeline:
        """Apply elliptical erosion or dilation to each image channel.

        Scale is width and height, or one size for both. Borders omit
        out-of-bounds taps. Structured masks use numeric min/max per
        plane, so semantic class IDs are ordered by their numeric value.
        """
        size = (scale, scale) if isinstance(scale, int) else scale
        return Pipeline(
            self._inner.morphological(size, operation), as_numpy=self.as_numpy
        )

    def safe_rotate(
        self,
        angle_range: tuple[float, float] = (-90, 90),
        *,
        interpolation: str = "bilinear",
        fill: int | Iterable[int] = 0,
        fill_mask: int = 0,
    ) -> Pipeline:
        """Rotate uint8 images counterclockwise and fit their full extent.

        Output keeps its original dimensions. Areas outside the rotated
        image use constant fill. Structured masks use nearest sampling.
        """
        inner = self._inner.safe_rotate(
            angle_range,
            interpolation=interpolation,
            fill=_normalize_fill(fill),
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def square_symmetry(self, group_element: str | None = None) -> Pipeline:
        """Apply one of the eight square symmetries to the image and targets.

        Use e, r90, r180, r270, v (mirror across the vertical axis),
        h (mirror across the horizontal axis), t, or hvt. None samples
        uniformly. Axis-swapping elements also work on rectangular images.
        """
        return Pipeline(
            self._inner.square_symmetry(group_element), as_numpy=self.as_numpy
        )

    def d4(self, group_element: str | None = None) -> Pipeline:
        """Alias for square_symmetry."""
        return self.square_symmetry(group_element)

    def random_rotate90(self) -> Pipeline:
        """Sample 0, 90, 180, or 270 degrees counterclockwise with equal probability.

        Odd quarter turns swap height and width. HWC and CHW are preserved,
        and structured composition transforms image and targets together.
        """
        return Pipeline(self._inner.random_rotate90(), as_numpy=self.as_numpy)

    def transpose(self) -> Pipeline:
        """Exchange height and width in HWC or CHW images and aligned targets."""
        return Pipeline(self._inner.transpose(), as_numpy=self.as_numpy)

    def channel_swap(self, channel_order: Iterable[int] = (2, 1, 0)) -> Pipeline:
        """Apply a fixed channel order. The default swaps red and blue.

        The order must contain each input channel index exactly once.
        """
        return self.permute_channels(channel_order)

    def permute_channels(self, permutation: Iterable[int]) -> Pipeline:
        """Reorder channels with a permutation containing each channel once."""
        return Pipeline(
            self._inner.permute_channels(list(permutation)), as_numpy=self.as_numpy
        )

    def random_channel_permutation(self) -> Pipeline:
        """Uniformly shuffle image channels using the pipeline random stream."""
        return Pipeline(
            self._inner.random_channel_permutation(), as_numpy=self.as_numpy
        )

    def random_photometric_distort(
        self,
        brightness: Iterable[float] = (0.875, 1.125),
        contrast: Iterable[float] = (0.5, 1.5),
        saturation: Iterable[float] = (0.5, 1.5),
        hue: Iterable[float] = (-0.05, 0.05),
        probability: float = 0.5,
    ) -> Pipeline:
        """Sample brightness, contrast placement, saturation, hue and channels.

        Each color adjustment and the final channel shuffle uses its own
        probability draw. Contrast runs either before or after saturation/hue.
        """
        return Pipeline(
            self._inner.random_photometric_distort(
                list(brightness),
                list(contrast),
                list(saturation),
                list(hue),
                probability,
            ),
            as_numpy=self.as_numpy,
        )

    def random_resize(
        self, min_size: int, max_size: int, interpolation: str = "bilinear"
    ) -> Pipeline:
        """Resize the short edge to an integer in [min_size, max_size)."""
        return Pipeline(
            self._inner.random_resize(min_size, max_size, interpolation),
            as_numpy=self.as_numpy,
        )

    def random_shortest_size(
        self,
        min_size: int | Iterable[int],
        max_size: int | None = None,
        interpolation: str = "bilinear",
    ) -> Pipeline:
        """Choose a short edge uniformly, optionally capping the long edge."""
        sizes = [min_size] if isinstance(min_size, int) else list(min_size)
        return Pipeline(
            self._inner.random_shortest_size(sizes, max_size, interpolation),
            as_numpy=self.as_numpy,
        )

    def scale_jitter(
        self,
        width: int,
        height: int,
        scale_range: Iterable[float] = (0.1, 2.0),
        interpolation: str = "bilinear",
    ) -> Pipeline:
        """Fit within target width/height, then sample a multiplicative scale."""
        return Pipeline(
            self._inner.scale_jitter(width, height, list(scale_range), interpolation),
            as_numpy=self.as_numpy,
        )

    def random_zoom_out(
        self,
        fill: float | Iterable[float] = 0.0,
        side_range: Iterable[float] = (1.0, 4.0),
        probability: float = 0.5,
    ) -> Pipeline:
        """Place the image randomly on an expanded canvas with native-range fill."""
        return Pipeline(
            self._inner.random_zoom_out(
                _normalize_fill(fill), list(side_range), probability
            ),
            as_numpy=self.as_numpy,
        )

    def gaussian_noise(
        self, mean: float = 0.0, sigma: float = 0.1, clip: bool = True
    ) -> Pipeline:
        """Add Gaussian noise using mean/sigma in the [0, 1] convention.

        Float32 output clips to [0, 1]; uint8 noise is scaled by 255 and clips
        to [0, 255]. With ``clip=False``, uint8 arithmetic wraps on conversion.
        """
        return Pipeline(
            self._inner.gaussian_noise(mean, sigma, clip), as_numpy=self.as_numpy
        )

    def letterbox(
        self,
        width: int,
        height: int,
        *,
        interpolation: str = "bilinear",
        fill: float = 0.0,
        mask_fill: int = 0,
    ) -> Pipeline:
        """Fit uint8 RGB inside a fixed canvas and center it.

        When applied to annotated samples, masks use nearest-neighbor resizing
        and their own padding value. Odd padding goes on the right or bottom.
        """
        return Pipeline(
            self._inner.letterbox(
                width,
                height,
                interpolation=interpolation,
                fill=fill,
                mask_fill=mask_fill,
            ),
            as_numpy=self.as_numpy,
        )

    def additive_noise(
        self,
        noise_type: str = "uniform",
        spatial_mode: str = "constant",
        *,
        ranges: list[tuple[float, float]] | None = None,
        mean_range: tuple[float, float] = (0.0, 0.0),
        scale_range: tuple[float, float] = (0.1, 0.1),
        alpha_range: tuple[float, float] = (0.5, 1.5),
        beta_range: tuple[float, float] = (0.5, 1.5),
        patch_count_range: tuple[int, int] = (1, 1),
        patch_height_range: tuple[float, float] = (0.1, 1.0),
        patch_width_range: tuple[float, float] = (0.1, 1.0),
        per_channel: bool = False,
    ) -> Pipeline:
        """Add seeded offsets to uint8 or normalized float32 HWC and clip.

        Constant samples per channel, per_pixel samples per element, and
        shared samples one offset per pixel for all channels. Uniform accepts
        one range or one per channel, with one required for shared mode.
        Scale is Gaussian standard deviation, Laplace scale, or beta amplitude
        after mapping beta variates to [-1, 1]. Beta shapes are in [1e-4, 1e6].
        Patch mode samples noise once at each pixel in the union of sampled
        rectangles. Patch dimensions are fractions of the image dimensions.
        Set per_channel in patch mode to sample each channel independently.
        """
        inner = self._inner.additive_noise(
            noise_type,
            spatial_mode,
            ranges=ranges,
            mean_range=mean_range,
            scale_range=scale_range,
            alpha_range=alpha_range,
            beta_range=beta_range,
            patch_count_range=patch_count_range,
            patch_height_range=patch_height_range,
            patch_width_range=patch_width_range,
            per_channel=per_channel,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def multiplicative_noise(
        self,
        multiplier: tuple[float, float] = (0.9, 1.1),
        *,
        per_channel: bool = False,
        elementwise: bool = False,
    ) -> Pipeline:
        """Multiply uint8 or normalized float32 HWC by seeded uniform gains.

        Gain bounds are finite and nonnegative. Set per_channel for separate
        gains by channel and elementwise for separate gains by pixel. The
        default samples one gain per image. Output is clipped.
        """
        inner = self._inner.multiplicative_noise(
            multiplier, per_channel=per_channel, elementwise=elementwise
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def random_sun_flare(
        self,
        flare_roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.5),
        angle_range: tuple[float, float] = (0.0, 1.0),
        num_flare_circles_range: tuple[int, int] = (6, 10),
        src_radius: int = 400,
        src_color: tuple[int, int, int] = (255, 255, 255),
        physics_based: bool = False,
    ) -> Pipeline:
        """Add a seeded optical flare to uint8 or normalized float32 HWC RGB.

        Angles are fractions of a turn, radius is in pixels, and color is RGB.
        Set physics_based for diffraction rays and screen blending.
        """
        inner = self._inner.random_sun_flare(
            flare_roi,
            angle_range,
            num_flare_circles_range,
            src_radius,
            src_color,
            physics_based,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def lens_flare(
        self,
        flare_roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.5),
        num_ghosts_range: tuple[int, int] = (3, 7),
        intensity_range: tuple[float, float] = (0.3, 0.7),
        num_rays_range: tuple[int, int] = (4, 8),
        bloom_range: tuple[float, float] = (0.01, 0.05),
    ) -> Pipeline:
        """Add a seeded optical flare to uint8 or normalized float32 HWC RGB.

        Source-position coordinates and bloom radius are normalized.
        Ghosts and starburst rays use screen blending.
        """
        inner = self._inner.lens_flare(
            flare_roi, num_ghosts_range, intensity_range, num_rays_range, bloom_range
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def random_brightness_contrast(
        self,
        brightness_range: tuple[float, float] = (-0.2, 0.2),
        contrast_range: tuple[float, float] = (-0.2, 0.2),
        *,
        brightness_by_max: bool = False,
        ensure_safe_output: bool = False,
    ) -> Pipeline:
        """Sample brightness and contrast once per uint8 or float32 HWC image.

        By default apply mean-centered contrast followed by brightness
        multiplication, each using 1 + adjustment. With brightness_by_max,
        apply contrast about zero then add brightness in normalized units.
        Safe output projects the combined gain and offset into the range
        that maps [0, 1] into [0, 1].
        """
        inner = self._inner.random_brightness_contrast(
            brightness_range,
            contrast_range,
            brightness_by_max=brightness_by_max,
            ensure_safe_output=ensure_safe_output,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def hue_saturation_value(
        self,
        hue_shift_range: tuple[float, float] = (-20, 20),
        sat_shift_range: tuple[float, float] = (-30, 30),
        val_shift_range: tuple[float, float] = (-20, 20),
    ) -> Pipeline:
        """Sample HSV offsets per uint8 or normalized float32 HWC image.

        Hue wraps in degrees. Saturation and value use 8-bit units and
        are clipped after adjustment. Grayscale uses the value offset alone.
        """
        inner = self._inner.hue_saturation_value(
            hue_shift_range, sat_shift_range, val_shift_range
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def halftone(
        self,
        dot_size_range: tuple[int, int] = (4, 10),
        blend_range: tuple[float, float] = (0.0, 0.5),
    ) -> Pipeline:
        """Render colored dots on black for uint8 or normalized float32 HWC.

        Sample the cell size in pixels and the original-image blend per
        image. Mean cell luma controls radius. Edge cells use their actual
        dimensions. A blend of one keeps the original.
        """
        return Pipeline(
            self._inner.halftone(dot_size_range, blend_range), as_numpy=self.as_numpy
        )

    def dithering(
        self,
        method: str = "error_diffusion",
        n_colors: int = 2,
        color_mode: str = "grayscale",
        error_diffusion_algorithm: str = "floyd_steinberg",
        bayer_matrix_size: int = 4,
        serpentine: bool = False,
        noise_range: tuple[float, float] = (-0.5, 0.5),
    ) -> Pipeline:
        """Quantize uint8 or normalized float32 HWC to 2–256 levels per channel.

        Ordered uses a Bayer threshold, random adds seeded noise in palette
        step units, and error_diffusion propagates quantization residuals.
        Grayscale repeats dithered luma across the input channels.
        """
        inner = self._inner.dithering(
            method,
            n_colors,
            color_mode,
            error_diffusion_algorithm,
            bayer_matrix_size,
            serpentine,
            noise_range,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def ringing_overshoot(
        self,
        blur_range: tuple[int, int] = (7, 15),
        cutoff_range: tuple[float, float] = (math.pi / 4, math.pi / 2),
    ) -> Pipeline:
        """Create edge ringing with a radial sinc filter on uint8 or float32 HWC.

        Sample an odd kernel size and a cutoff in radians per pixel from
        (0, pi). Use reflected borders and clip the final output.
        """
        return Pipeline(
            self._inner.ringing_overshoot(blur_range, cutoff_range),
            as_numpy=self.as_numpy,
        )

    def enhance(
        self, mode: str = "edge", alpha_range: tuple[float, float] = (0.5, 1.0)
    ) -> Pipeline:
        """Blend a local edge or detail preset into uint8 or float32 HWC.

        Alpha is sampled once per image. Zero is identity, one applies
        the full preset, and larger values strengthen the effect.
        Borders reflect without repeating the edge. Output is clipped.
        """
        return Pipeline(self._inner.enhance(mode, alpha_range), as_numpy=self.as_numpy)

    def emboss(
        self,
        alpha_range: tuple[float, float] = (0.2, 0.5),
        strength_range: tuple[float, float] = (0.2, 0.7),
    ) -> Pipeline:
        """Add directional relief to uint8 or normalized float32 HWC.

        Sample alpha and strength once per image. Alpha blends the relief
        with the original; strength scales the diagonal differences.
        The filter uses reflected borders and clips its final output.
        """
        return Pipeline(
            self._inner.emboss(alpha_range, strength_range), as_numpy=self.as_numpy
        )

    def exposure_matching(
        self,
        target_mean_range: tuple[float, float] = (0.3, 0.5),
        gain_range: tuple[float, float] | None = None,
    ) -> Pipeline:
        """Match each uint8 or normalized float32 HWC image to a sampled mean.

        The gain is the target divided by the mean of all image channels
        and pixels. Optional gain bounds limit the adjustment. Black images
        stay black, and clipping can prevent reaching the target exactly.
        """
        inner = self._inner.exposure_matching(target_mean_range, gain_range)
        return Pipeline(inner, as_numpy=self.as_numpy)

    def fancy_pca(self, alpha: float = 0.1) -> Pipeline:
        """Add seeded covariance-weighted color offsets to uint8 or float32 HWC.

        Compute PCA in normalized intensity units. Each principal axis
        contributes its variance times a Gaussian sample of standard
        deviation alpha. Grayscale uses its scalar variance.
        """
        return Pipeline(self._inner.fancy_pca(alpha), as_numpy=self.as_numpy)

    def colorize(
        self,
        black_range: tuple[tuple[int, int, int], tuple[int, int, int]] = (
            (0, 0, 0),
            (0, 0, 0),
        ),
        white_range: tuple[tuple[int, int, int], tuple[int, int, int]] = (
            (255, 255, 255),
            (255, 255, 255),
        ),
        mid_range: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None,
        mid_value_range: tuple[int, int] = (127, 127),
    ) -> Pipeline:
        """Map one-channel uint8 or normalized float32 HWC to three-channel RGB.

        RGB anchors and the optional midpoint use inclusive 8-bit ranges.
        Each anchor is sampled per image, then interpolated by intensity.
        """
        inner = self._inner.colorize(
            black_range, white_range, mid_range, mid_value_range
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def to_sepia(self, alpha: float = 1.0) -> Pipeline:
        """Apply a sepia matrix to uint8 or normalized float32 HWC RGB.

        Blend the transformed RGB with the original using alpha in [0, 1],
        then clip. Grayscale is unchanged.
        """
        return Pipeline(self._inner.to_sepia(alpha), as_numpy=self.as_numpy)

    def rgb_shift(
        self,
        r_shift_range: tuple[float, float] = (-20, 20),
        g_shift_range: tuple[float, float] = (-20, 20),
        b_shift_range: tuple[float, float] = (-20, 20),
    ) -> Pipeline:
        """Sample one offset per RGB channel for uint8 or float32 HWC RGB.

        Ranges use 8-bit intensity units in [-255, 255] for both dtypes.
        Float32 offsets are divided by 255, then output is clipped.
        """
        inner = self._inner.rgb_shift(r_shift_range, g_shift_range, b_shift_range)
        return Pipeline(inner, as_numpy=self.as_numpy)

    def random_gamma(self, gamma_range: tuple[float, float] = (80, 120)) -> Pipeline:
        """Power-law correction for uint8 or normalized float32 HWC.

        Sample once per image and divide by 100 for the exponent. A range
        of (100, 100) is identity.
        """
        return Pipeline(self._inner.random_gamma(gamma_range), as_numpy=self.as_numpy)

    def random_fog(
        self, fog_coef_range: tuple[float, float] = (0.3, 1.0), alpha_coef: float = 0.08
    ) -> Pipeline:
        """Blend seeded soft white fog patches into uint8 or float32 HWC RGB.

        Both coefficients are in [0, 1]. Zero intensity or opacity is identity.
        """
        return Pipeline(
            self._inner.random_fog(fog_coef_range, alpha_coef), as_numpy=self.as_numpy
        )

    def atmospheric_fog(
        self,
        density_range: tuple[float, float] = (1.0, 3.0),
        fog_color: tuple[int, int, int] = (200, 200, 200),
        depth_mode: str = "linear",
    ) -> Pipeline:
        """Blend fog using exponential attenuation on uint8 or float32 HWC RGB.

        Density is finite and nonnegative. Synthetic depth increases toward
        the top (linear), top-left (diagonal), or corners (radial).
        """
        return Pipeline(
            self._inner.atmospheric_fog(density_range, fog_color, depth_mode),
            as_numpy=self.as_numpy,
        )

    def spatter(
        self,
        mean_range: tuple[float, float] = (0.65, 0.65),
        std_range: tuple[float, float] = (0.3, 0.3),
        gauss_sigma_range: tuple[float, float] = (2.0, 3.0),
        cutout_threshold_range: tuple[float, float] = (0.68, 0.68),
        intensity_range: tuple[float, float] = (0.6, 0.6),
        mode: str = "rain",
        color: tuple[int, int, int] | None = None,
    ) -> Pipeline:
        """Add seeded rain highlights or mud occlusion to uint8 or float32 HWC RGB.

        Threshold controls drop coverage, sigma controls edge softness, and
        intensity scales the overlay. Color, when supplied, is uint8 RGB.
        """
        inner = self._inner.spatter(
            mean_range,
            std_range,
            gauss_sigma_range,
            cutout_threshold_range,
            intensity_range,
            mode,
            color,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def random_gravel(
        self,
        gravel_roi: tuple[float, float, float, float] = (0.1, 0.4, 0.9, 0.9),
        number_of_patches: int = 2,
    ) -> Pipeline:
        """Scatter seeded clusters of gravel on uint8 or float32 HWC RGB.

        The ROI is (left, top, right, bottom) in normalized coordinates.
        Zero patches leaves the image unchanged.
        """
        return Pipeline(
            self._inner.random_gravel(gravel_roi, number_of_patches),
            as_numpy=self.as_numpy,
        )

    def random_snow(
        self,
        snow_point_range: tuple[float, float] = (0.1, 0.3),
        brightness_coeff: float = 2.5,
        method: str = "bleach",
    ) -> Pipeline:
        """Simulate snow on uint8 or normalized float32 HWC RGB.

        Bleach scales HSL lightness above the sampled threshold.
        Texture adds a seeded, cool-toned snow layer with more coverage
        at the top of the image and sparse sparkles. A zero snow point
        leaves the image unchanged.
        """
        inner = self._inner.random_snow(snow_point_range, brightness_coeff, method)
        return Pipeline(inner, as_numpy=self.as_numpy)

    def random_rain(
        self,
        slant_range: tuple[float, float] = (-10, 10),
        drop_length: int | None = None,
        drop_width: int = 1,
        drop_color: tuple[int, int, int] = (200, 200, 200),
        blur_value: int = 7,
        brightness_coefficient: float = 0.7,
        rain_type: str = "default",
    ) -> Pipeline:
        """Add seeded semi-transparent streaks to uint8 or float32 HWC RGB.

        Slant is measured from vertical in degrees. Length and width are in
        pixels. Use blur_value=1 to skip box smoothing. Rain type controls
        density and default streak length.
        """
        inner = self._inner.random_rain(
            slant_range,
            drop_length,
            drop_width,
            drop_color,
            blur_value,
            brightness_coefficient,
            rain_type,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def random_shadow(
        self,
        shadow_roi: tuple[float, float, float, float] = (0, 0.5, 1, 1),
        num_shadows_range: tuple[int, int] = (1, 2),
        shadow_dimension: int = 5,
        shadow_intensity_range: tuple[float, float] = (0.5, 0.5),
    ) -> Pipeline:
        """Darken random polygons in a normalized ROI on uint8 or float32 HWC.

        The ROI is (left, top, right, bottom). A polygon transmits one minus
        its sampled intensity. Transmittance multiplies where shadows overlap.
        """
        inner = self._inner.random_shadow(
            shadow_roi, num_shadows_range, shadow_dimension, shadow_intensity_range
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def plasma_shadow(
        self,
        shadow_intensity_range: tuple[float, float] = (0.3, 0.7),
        plasma_size: int = 256,
        roughness: float = 3.0,
    ) -> Pipeline:
        """Darken pixels proportionally to a seeded plasma field.

        Accepts uint8 or normalized float32 HWC. Plasma size sets the field
        resolution (2–1024), and larger roughness preserves more fine detail.
        """
        return Pipeline(
            self._inner.plasma_shadow(shadow_intensity_range, plasma_size, roughness),
            as_numpy=self.as_numpy,
        )

    def plasma_brightness_contrast(
        self,
        brightness_range: tuple[float, float] = (-0.3, 0.3),
        contrast_range: tuple[float, float] = (-0.3, 0.3),
        plasma_size: int = 256,
        roughness: float = 3.0,
    ) -> Pipeline:
        """Vary brightness and contrast about midgray using a seeded plasma field.

        Accepts uint8 or normalized float32 HWC. Plasma size sets the field
        resolution (2–1024), and larger roughness preserves more fine detail.
        """
        return Pipeline(
            self._inner.plasma_brightness_contrast(
                brightness_range, contrast_range, plasma_size, roughness
            ),
            as_numpy=self.as_numpy,
        )

    def illumination(
        self,
        mode: str = "linear",
        intensity_range: tuple[float, float] = (0.01, 0.2),
        effect_type: str = "both",
    ) -> Pipeline:
        """Apply a seeded smooth gain to uint8 or normalized float32 HWC.

        Linear samples a direction, corner samples a corner, and gaussian
        samples a spotlight center and spread. Intensity in [0, 1] bounds
        the peak gain change. Effect selects brightening, darkening, or
        a random choice of the two.
        """
        return Pipeline(
            self._inner.illumination(mode, intensity_range, effect_type),
            as_numpy=self.as_numpy,
        )

    def film_grain(
        self,
        intensity_range: tuple[float, float] = (0.1, 0.3),
        grain_size_range: tuple[int, int] = (1, 3),
        *,
        per_channel: bool = False,
    ) -> Pipeline:
        """Add seeded Gaussian grain to uint8 or normalized float32 HWC.

        Grain size divides the field resolution before bilinear upsampling.
        Grain amplitude is proportional to inverse luma. Set per_channel to
        sample independent fields for each channel. Output is clipped.
        """
        inner = self._inner.film_grain(
            intensity_range, grain_size_range, per_channel=per_channel
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def iso_noise(
        self,
        color_shift_range: tuple[float, float] = (0.01, 0.05),
        intensity_range: tuple[float, float] = (0.1, 0.5),
    ) -> Pipeline:
        """Add seeded luma and chroma noise to uint8 or normalized float32 HWC RGB.

        Both ranges are in [0, 1]. Intensity scales both components, while
        color shift controls chroma rotation in fractions of a turn. Luma
        noise grows with the square root of luma. Output is clipped.
        """
        return Pipeline(
            self._inner.iso_noise(color_shift_range, intensity_range),
            as_numpy=self.as_numpy,
        )

    def glass_blur(
        self, sigma: float = 0.7, max_delta: int = 4, iterations: int = 2
    ) -> Pipeline:
        """Smooth, exchange nearby pixels, then smooth uint8 or float32 HWC again.

        Each pass exchanges whole pixels with partners within max_delta on
        each axis, clipped to the image. Sigma is in [0, 10]; zero skips
        smoothing. Use a positive max_delta and 1–32 passes.
        """
        return Pipeline(
            self._inner.glass_blur(sigma, max_delta, iterations), as_numpy=self.as_numpy
        )

    def zoom_blur(
        self,
        max_factor_range: tuple[float, float] = (1.0, 1.31),
        step_factor_range: tuple[float, float] = (0.01, 0.03),
    ) -> Pipeline:
        """Average uint8 or float32 HWC with bilinear zooms about the pixel center.

        Sample a maximum factor and a positive step per image, then average
        the original with factors 1 + n * step up to the maximum. The ranges
        may allow at most 128 zoomed samples per image.
        """
        return Pipeline(
            self._inner.zoom_blur(max_factor_range, step_factor_range),
            as_numpy=self.as_numpy,
        )

    def stochastic_convolution(
        self,
        kernel_range: tuple[int, int] = (3, 7),
        strength_range: tuple[float, float] = (0.0, 1.0),
        *,
        per_channel: bool = False,
        padding_mode: str = "reflect",
    ) -> Pipeline:
        """Apply an identity kernel plus Gaussian tap noise to uint8 or float32 HWC.

        The sampled strength divided by the kernel width is the noise standard
        deviation. Kernels are shared across channels by default. Padding modes
        are constant (zero), edge, reflect, and symmetric. Float32 inputs use
        the normalized [0, 1] range. Zero strength gives exact identity.
        """
        inner = self._inner.stochastic_convolution(
            kernel_range,
            strength_range,
            per_channel=per_channel,
            padding_mode=padding_mode,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def advanced_blur(
        self,
        kernel_range: tuple[int, int] = (3, 7),
        sigma_x_range: tuple[float, float] = (0.2, 1.0),
        sigma_y_range: tuple[float, float] = (0.2, 1.0),
        rotate_range: tuple[float, float] = (-90.0, 90.0),
        beta_range: tuple[float, float] = (0.5, 8.0),
        noise_range: tuple[float, float] = (0.75, 1.25),
    ) -> Pipeline:
        """Apply a seeded generalized Gaussian filter to uint8 or float32 HWC.

        Sigma controls the spread along each axis. Rotation is in degrees.
        Beta controls the falloff shape. Positive noise factors perturb each
        tap before normalization. Borders reflect without repeating the edge.
        """
        inner = self._inner.advanced_blur(
            kernel_range,
            sigma_x_range,
            sigma_y_range,
            rotate_range,
            beta_range,
            noise_range,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def blur(self, kernel_range: tuple[int, int] = (3, 7)) -> Pipeline:
        """Average uint8 or float32 HWC pixels using a seeded square box filter.

        Sample an odd size from the inclusive range (odd endpoints in 3–127).
        Reflect neighbors at the border without repeating the edge pixel.
        """
        return Pipeline(self._inner.blur(kernel_range), as_numpy=self.as_numpy)

    def median_blur(self) -> Pipeline:
        """Apply a 3×3 median per channel to uint8 HWC grayscale or RGB.

        Out-of-bounds neighbors use the nearest border pixel.
        """
        return Pipeline(self._inner.median_blur(), as_numpy=self.as_numpy)

    def planckian_jitter(
        self, temperature_range: tuple[float, float] = (3000, 15000)
    ) -> Pipeline:
        """Sample a blackbody temperature uniformly in kelvin, from 3000 to 15000.

        Apply linear-sRGB gains relative to a neutral 6500 K blackbody,
        keeping green fixed. Inputs are uint8 or normalized float32 sRGB
        in HWC order. Output is clipped to the input's nominal range.
        """
        return Pipeline(
            self._inner.planckian_jitter(temperature_range), as_numpy=self.as_numpy
        )

    def vignetting(
        self,
        intensity_range: tuple[float, float] = (0.2, 0.5),
        center_range: tuple[float, float] = (0.3, 0.7),
    ) -> Pipeline:
        """Darken uint8 or float32 HWC images using seeded radial falloff.

        Each center coordinate is sampled independently as a fraction of its
        pixel axis. Intensity is the fractional loss at the farthest corner.
        """
        return Pipeline(
            self._inner.vignetting(intensity_range, center_range),
            as_numpy=self.as_numpy,
        )

    def random_tone_curve(self, scale: float = 0.1) -> Pipeline:
        """Apply one seeded monotone tone curve to all uint8 HWC RGB channels."""
        return Pipeline(self._inner.random_tone_curve(scale), as_numpy=self.as_numpy)

    def clahe(
        self, clip_limit: float = 2.0, *, grid: tuple[int, int] = (8, 8)
    ) -> Pipeline:
        """Equalize local luminance in uint8 HWC grayscale or RGB images.

        Grid is (columns, rows). Clip limit scales the average histogram
        bin size, and neighboring tile mappings are blended bilinearly.
        """
        return Pipeline(
            self._inner.clahe(clip_limit, grid=grid), as_numpy=self.as_numpy
        )

    def chromatic_aberration(
        self,
        red_range: tuple[float, float] = (0.0, 0.05),
        blue_range: tuple[float, float] = (-0.05, 0.0),
        *,
        interpolation: str = "bilinear",
    ) -> Pipeline:
        """Radially resample red and blue in uint8 HWC RGB, with edge extension.

        Sample one coefficient from each range per image. Positive coefficients
        sample farther from the center. Green and annotation coordinates are unchanged.
        """
        return Pipeline(
            self._inner.chromatic_aberration(
                red_range, blue_range, interpolation=interpolation
            ),
            as_numpy=self.as_numpy,
        )

    def defocus(self, radius_range: tuple[int, int] = (1, 3)) -> Pipeline:
        """Blur uint8 HWC RGB with a uniform disk and reflected borders.

        Sample one integer radius from the inclusive bounds for each image.
        Radius zero is an identity.
        """
        return Pipeline(self._inner.defocus(radius_range), as_numpy=self.as_numpy)

    def channel_dropout(
        self,
        channels_to_drop: Iterable[int] | None = None,
        dropout_ratio: float = 0.5,
        fill: float | str = 0,
    ) -> Pipeline:
        """Replace a seeded subset of eligible channels in uint8 or float32 images.

        The count is rounded half-up and capped to retain at least one
        channel. Fill is a constant in input intensity units or "mean" for
        each selected channel's spatial mean. Preserves HWC and CHW.
        """
        eligible = None if channels_to_drop is None else list(channels_to_drop)
        return Pipeline(
            self._inner.channel_dropout(eligible, dropout_ratio, fill),
            as_numpy=self.as_numpy,
        )

    def grid_mask(
        self,
        num_grid_range: tuple[int, int] = (3, 7),
        line_width_range: tuple[float, float] = (0.2, 0.5),
        rotation_range: tuple[float, float] = (0, 0),
        *,
        fill: float = 0,
        fill_mask: int | None = None,
    ) -> Pipeline:
        """Fill rotated grid lines on uint8 or float32 HWC or CHW images.

        The shorter side defines the grid period. Width is the fraction of
        each period covered by a line. Rotation is in radians about the
        image center. Structured masks can share the covered region.
        """
        inner = self._inner.grid_mask(
            num_grid_range,
            line_width_range,
            rotation_range,
            fill=fill,
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def xy_masking(
        self,
        num_masks_x_range: tuple[int, int] = (0, 0),
        num_masks_y_range: tuple[int, int] = (0, 0),
        mask_x_length_range: tuple[int, int] | tuple[float, float] = (0, 0),
        mask_y_length_range: tuple[int, int] | tuple[float, float] = (0, 0),
        *,
        fill: float = 0,
        fill_mask: int | None = None,
    ) -> Pipeline:
        """Fill seeded vertical (X) and horizontal (Y) strips.

        Integer lengths are pixels; fractional lengths scale by the
        corresponding axis. Strips may overlap. Structured masks can
        share the fill region, and fully occluded instances are removed.
        Preserves uint8 or float32 and HWC or CHW layout.
        """
        inner = self._inner.xy_masking(
            num_masks_x_range,
            num_masks_y_range,
            mask_x_length_range,
            mask_y_length_range,
            fill=fill,
            fill_mask=fill_mask,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def pixel_dropout(
        self,
        dropout_prob: float = 0.01,
        *,
        per_channel: bool = False,
        drop_value: float | Iterable[float] | None = 0,
        mask_drop_value: int | None = None,
    ) -> Pipeline:
        """Replace sampled pixels or independent channel elements.

        Fill is a scalar, one value per channel, or None for a seeded
        random fill per channel. Structured mask fill uses the shared
        spatial decisions and requires per_channel=False. Fully occluded
        boxes and associated instance annotations are removed.
        """
        fill = None if drop_value is None else _normalize_fill(drop_value)
        inner = self._inner.pixel_dropout(
            dropout_prob,
            per_channel=per_channel,
            drop_value=fill,
            mask_drop_value=mask_drop_value,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def coarse_dropout(
        self,
        holes: tuple[int, int] = (1, 4),
        *,
        hole_height: tuple[int, int] = (4, 8),
        hole_width: tuple[int, int] = (4, 8),
        fill: float = 0.0,
    ) -> Pipeline:
        """Fill random rectangles using inclusive count and pixel size ranges.

        Rectangles can overlap and are clipped in size to fit the image.
        Only image pixels are modified.
        """
        return Pipeline(
            self._inner.coarse_dropout(
                holes, hole_height=hole_height, hole_width=hole_width, fill=fill
            ),
            as_numpy=self.as_numpy,
        )

    def motion_blur(
        self,
        length_range: tuple[int, int] = (3, 7),
        *,
        angle_range: tuple[float, float] = (0.0, 180.0),
    ) -> Pipeline:
        """Blur uint8 HWC RGB along a line with reflected borders.

        Sample an odd length from the inclusive bounds and an angle in
        degrees from the horizontal axis, once per image.
        """
        return Pipeline(
            self._inner.motion_blur(length_range, angle_range=angle_range),
            as_numpy=self.as_numpy,
        )

    def unsharp_mask(
        self, sigma: float = 1.0, *, amount: float = 1.0, threshold: int = 0
    ) -> Pipeline:
        """Amplify Gaussian residuals on uint8 HWC RGB above a pixel threshold."""
        return Pipeline(
            self._inner.unsharp_mask(sigma, amount=amount, threshold=threshold),
            as_numpy=self.as_numpy,
        )

    def downscale(
        self,
        scale_range: tuple[float, float] = (0.25, 0.5),
        *,
        down_interpolation: str = "nearest",
        up_interpolation: str = "nearest",
    ) -> Pipeline:
        """Reduce and restore the resolution of a uint8 HWC RGB image.

        A single scale is sampled per image from the given range in (0, 1].
        The output keeps the input dimensions.
        """
        return Pipeline(
            self._inner.downscale(
                scale_range,
                down_interpolation=down_interpolation,
                up_interpolation=up_interpolation,
            ),
            as_numpy=self.as_numpy,
        )

    def salt_and_pepper(
        self, amount: float = 0.05, *, salt_ratio: float = 0.5
    ) -> Pipeline:
        """Replace each pixel with probability ``amount``, across all channels.

        Of the replaced pixels, ``salt_ratio`` is the probability of white
        (255 for uint8 or 1.0 for float32). The other replacements are black.
        """
        return Pipeline(
            self._inner.salt_and_pepper(amount, salt_ratio=salt_ratio),
            as_numpy=self.as_numpy,
        )

    def grid_dropout(
        self, unit_size: int, *, ratio: float = 0.5, fill: float = 0.0
    ) -> Pipeline:
        """Fill one square per grid cell at a shared random offset.

        The hole side is floor(unit_size * ratio), clamped to [1, unit_size - 1].
        The grid starts at the image origin and partial cells are clipped.
        Only image pixels are modified.
        """
        return Pipeline(
            self._inner.grid_dropout(unit_size, ratio=ratio, fill=fill),
            as_numpy=self.as_numpy,
        )

    def k_space_spike_noise(
        self,
        num_spikes_range: tuple[int, int] = (1, 5),
        *,
        intensity_range: tuple[float, float] = (0.1, 0.5),
        per_channel: bool = False,
    ) -> Pipeline:
        """Inject conjugate-paired spikes into the spatial Fourier spectrum."""
        return Pipeline(
            self._inner.k_space_spike_noise(
                num_spikes_range, intensity_range, per_channel
            ),
            as_numpy=self.as_numpy,
        )

    def he_stain(
        self,
        *,
        method: str = "random_preset",
        preset: str | None = None,
        stain_matrix=None,
        intensity_scale_range: tuple[float, float] = (0.7, 1.3),
        intensity_shift_range: tuple[float, float] = (-0.2, 0.2),
        augment_background: bool = False,
        residual_mode: str = "project",
    ) -> Pipeline:
        """Perturb hematoxylin and eosin concentrations in RGB optical density."""
        inner = self._inner.he_stain(
            method,
            preset,
            stain_matrix,
            intensity_scale_range,
            intensity_shift_range,
            augment_background,
            residual_mode,
        )
        return Pipeline(inner, as_numpy=self.as_numpy)

    def gibbs_ringing(
        self, retained_fraction_range: tuple[float, float] = (0.5, 0.9)
    ) -> Pipeline:
        """Simulate ringing by retaining a rectangular region of spatial frequencies."""
        return Pipeline(
            self._inner.gibbs_ringing(retained_fraction_range), as_numpy=self.as_numpy
        )

    def bias_field(
        self,
        *,
        std_range: tuple[float, float] = (0.0, 0.5),
        scale_range: tuple[float, float] = (0.025, 0.025),
        per_channel: bool = False,
    ) -> Pipeline:
        """Multiply intensities by a smooth gain field sampled on a coarse grid."""
        return Pipeline(
            self._inner.bias_field(std_range, scale_range, per_channel),
            as_numpy=self.as_numpy,
        )

    def rician_noise(
        self,
        std_range: tuple[float, float] = (0.05, 0.15),
        *,
        per_channel: bool = False,
    ) -> Pipeline:
        """Simulate MRI magnitude reconstruction from Gaussian real and imaginary noise."""
        return Pipeline(
            self._inner.rician_noise(std_range, per_channel), as_numpy=self.as_numpy
        )

    def shot_noise(self, intensity: float = 0.2) -> Pipeline:
        """Add Gaussian noise scaled by intensity * sqrt(max(pixel, 0) + 0.5).

        Call after scaling pixels to float32 [0, 1]. Output is clipped to [0, 1].
        """
        return Pipeline(self._inner.shot_noise(intensity), as_numpy=self.as_numpy)

    def webp(self, quality: int | Iterable[int]) -> Pipeline:
        """Round-trip uint8 gray or RGB through lossy WebP compression.

        Quality is sampled once per image from inclusive bounds in [1, 100].
        Preserves CHW or HWC layout and the input channel count.
        """
        return Pipeline(
            self._inner.webp(_normalize_compression_quality(quality, "WebP")),
            as_numpy=self.as_numpy,
        )

    def jpeg(self, quality: int | Iterable[int]) -> Pipeline:
        """JPEG encode/decode uint8 gray/RGB pixels; quality bounds are inclusive.

        Uses libjpeg-compatible encoding with 4:2:0 chroma subsampling for RGB;
        grayscale uses one component. Quality is sampled once per image.
        """
        qualities = _normalize_compression_quality(quality)
        return Pipeline(self._inner.jpeg(qualities), as_numpy=self.as_numpy)

    def rgb(self) -> Pipeline:
        """Convert decoded grayscale/gray-alpha/RGB/RGBA pixels to RGB.

        Alpha is discarded. Image decoding already produces RGB by default.
        """
        return Pipeline(self._inner.rgb(), as_numpy=self.as_numpy)

    def to_dtype(self, dtype: str, scale: bool = False) -> Pipeline:
        """Convert uint8/float32, scaling between [0,255] and [0,1] if requested."""
        return Pipeline(self._inner.to_dtype(dtype, scale), as_numpy=self.as_numpy)

    def convert_image_dtype(self, dtype: str) -> Pipeline:
        return Pipeline(self._inner.convert_image_dtype(dtype), as_numpy=self.as_numpy)

    def rotate(self, angle: int) -> Pipeline:
        return Pipeline(self._inner.rotate(angle), as_numpy=self.as_numpy)

    def arbitrary_rotate(
        self,
        angle: float,
        interpolation: str = "nearest",
        expand: bool = False,
        fill: int | Iterable[int] = 0,
        center: Iterable[float] | None = None,
    ) -> Pipeline:
        return Pipeline(
            self._inner.arbitrary_rotate(
                angle,
                interpolation,
                expand,
                _normalize_fill(fill),
                None if center is None else list(center),
            ),
            as_numpy=self.as_numpy,
        )

    def random_affine(
        self,
        degrees: float | Iterable[float],
        translate: Iterable[float] | None = None,
        scale: Iterable[float] | None = None,
        shear: float | Iterable[float] | None = None,
        interpolation: str = "nearest",
        fill: int | Iterable[int] = 0,
        shear_ranges: Iterable[float] | None = None,
    ) -> Pipeline:
        """Sample an affine transform using Rivet's per-image random stream.

        Degrees may be a scalar maximum or a two-bound interval. Scalar shear
        affects x; a shear pair retains legacy symmetric x/y maxima. Use
        ``shear_ranges`` for two x bounds or four x/y bounds instead."""
        if shear is not None and shear_ranges is not None:
            raise ValueError("pass either shear or shear_ranges, not both")
        if isinstance(shear, (int, float)) and shear < 0:
            raise ValueError("shear must be non-negative")
        return Pipeline(
            self._inner.random_affine(
                degrees,
                None if translate is None else list(translate),
                None if scale is None else list(scale),
                None
                if shear is None
                else (
                    [float(shear), 0.0]
                    if isinstance(shear, (int, float))
                    else list(shear)
                ),
                interpolation,
                _normalize_fill(fill),
                None if shear_ranges is None else list(shear_ranges),
            ),
            as_numpy=self.as_numpy,
        )

    def perspective(
        self,
        start_points: Iterable[Iterable[float]],
        end_points: Iterable[Iterable[float]],
        interpolation: str = "bilinear",
        fill: int | Iterable[int] = 0,
    ) -> Pipeline:
        return Pipeline(
            self._inner.perspective(
                [list(point) for point in start_points],
                [list(point) for point in end_points],
                interpolation,
                _normalize_fill(fill),
            ),
            as_numpy=self.as_numpy,
        )

    def random_perspective(
        self,
        distortion_scale: float = 0.5,
        probability: float = 0.5,
        interpolation: str = "bilinear",
        fill: int | Iterable[int] = 0,
    ) -> Pipeline:
        return Pipeline(
            self._inner.random_perspective(
                distortion_scale, probability, interpolation, _normalize_fill(fill)
            ),
            as_numpy=self.as_numpy,
        )

    def elastic_transform(
        self,
        alpha: float,
        sigma: float,
        interpolation: str = "bilinear",
        fill: int | Iterable[int] = 0,
    ) -> Pipeline:
        """Apply elastic displacement to the image and structured targets.

        Masks use nearest sampling. Keypoints invert the shared displacement
        field, falling back to the nearest sampled correspondence when needed.
        """
        return Pipeline(
            self._inner.elastic_transform(
                alpha, sigma, interpolation, _normalize_fill(fill)
            ),
            as_numpy=self.as_numpy,
        )

    def normalize(self, mean: list[float], std: list[float]) -> Pipeline:
        return Pipeline(self._inner.normalize(mean, std), as_numpy=self.as_numpy)

    def hwc_to_chw(self) -> Pipeline:
        return Pipeline(self._inner.hwc_to_chw(), as_numpy=self.as_numpy)

    def chw_to_hwc(self) -> Pipeline:
        return Pipeline(self._inner.chw_to_hwc(), as_numpy=self.as_numpy)

    def skip(self, count: int) -> Pipeline:
        return Pipeline(self._inner.skip(count), as_numpy=self.as_numpy)

    def take(self, count: int) -> Pipeline:
        return Pipeline(self._inner.take(count), as_numpy=self.as_numpy)

    def mixup(self, num_classes: int, alpha: float = 1.0) -> Pipeline:
        """Mix float32 images and emit [B, num_classes] float32 soft labels.

        Place after batch and all image transforms. Pair each item with the
        previous batch item (roll by one). A shared Beta(alpha, alpha)
        coefficient is drawn per output batch, independent of worker count.
        """
        if (
            isinstance(num_classes, bool)
            or not isinstance(num_classes, int)
            or num_classes <= 0
        ):
            raise ValueError("num_classes must be a positive integer")
        return Pipeline(self._inner.batch_mix(alpha, num_classes, False))

    def cutmix(self, num_classes: int, alpha: float = 1.0) -> Pipeline:
        """Cut/paste from the previous item and mix labels by actual patch area.

        Accept uint8 or float32 images. Place after batch and all image
        transforms. Tail batches use their actual size, including size one.
        """
        if (
            isinstance(num_classes, bool)
            or not isinstance(num_classes, int)
            or num_classes <= 0
        ):
            raise ValueError("num_classes must be a positive integer")
        return Pipeline(self._inner.batch_mix(alpha, num_classes, True))

    def batch(self, size: int, *, drop_last: bool = False) -> Pipeline:
        """Group source samples; multi-view crops yield ``size * V`` images.

        ``drop_last`` drops incomplete source batches, keeping whole view groups.
        """
        return Pipeline(
            self._inner.batch(size, drop_last),
            as_numpy=self.as_numpy,
        )

    def seed(self, seed: int) -> Pipeline:
        """Set the pipeline-owned seed for sampling and transforms."""
        return Pipeline(self._inner.seed(seed), as_numpy=self.as_numpy)

    def shuffle(self, seed: int | None = None) -> Pipeline:
        """Deterministically shuffle the sampled window.

        The same seed reproduces the same order at any worker count.
        If ``seed`` is omitted, use the pipeline-owned seed configured by
        :meth:`seed`; ``.epoch(epoch)`` changes both sampler and transform
        namespaces.
        """
        return Pipeline(
            self._inner.shuffle(seed),
            as_numpy=self.as_numpy,
        )

    def epoch(self, epoch: int) -> Pipeline:
        """Set the deterministic augmentation epoch without reordering data."""
        return Pipeline(self._inner.epoch(epoch), as_numpy=self.as_numpy)

    def workers(self, num_workers: int) -> Pipeline:
        """Load samples on a persistent pool of `num_workers` threads.

        Zero (the default) keeps synchronous loading; ordering and batch
        contents are identical for any worker count.
        """
        return Pipeline(
            self._inner.workers(num_workers),
            as_numpy=self.as_numpy,
        )

    def prefetch_batches(self, prefetch: int) -> Pipeline:
        """Prepare `prefetch` future batches ahead (worker pools only).

        The current batch plus `prefetch` more are in flight; ``0`` keeps
        only the current batch running.
        """
        return Pipeline(
            self._inner.prefetch_batches(prefetch),
            as_numpy=self.as_numpy,
        )

    def stage_queue_max_bytes(self, max_bytes: int) -> Pipeline:
        """Limit payload bytes in each persistent queue and pending encoded batch."""
        return Pipeline(
            self._inner.stage_queue_max_bytes(max_bytes), as_numpy=self.as_numpy
        )

    def dag_max_value_logical_bytes(self, max_bytes: int) -> Pipeline:
        """Limit the reported logical size of a single DAG output after allocation."""
        return Pipeline(
            self._inner.dag_max_value_logical_bytes(max_bytes), as_numpy=self.as_numpy
        )

    def dag_managed_budget_bytes(self, max_bytes: int) -> Pipeline:
        """Limit managed decode and batch tensor storage in DAG execution."""
        return Pipeline(
            self._inner.dag_managed_budget_bytes(max_bytes),
            as_numpy=self.as_numpy,
        )

    def with_numpy(self, enabled: bool = True) -> Pipeline:
        return Pipeline(self._inner, as_numpy=enabled)

    def execute(
        self,
        *,
        as_numpy: bool | None = None,
        device: str | None = None,
        device_prefetch: int | None = None,
        options: ImageOptimizationOptions | None = None,
    ) -> DataLoader:
        """Return a loader, optionally placing each tensor batch on device.

        Eligible transforms run as batched Tensor IR on the requested
        device, or on CPU for NumPy output. Pass ImageOptimizationOptions
        with tensor_ir=False to use the worker implementation.

        Direct batch reads with one fused CUDA region submit asynchronously
        on demand. Other device paths prefetch two batches by default. Set
        device_prefetch=0 for on-demand execution.
        """
        from ._loader import DataLoader

        return DataLoader(
            self,
            as_numpy=self.as_numpy if as_numpy is None else as_numpy,
            device=device,
            device_prefetch=device_prefetch,
            options=options,
        )
