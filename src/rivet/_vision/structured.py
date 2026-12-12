"""Native batch augmentation, instance annotations and decoded video samples."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral
from typing import Any

import numpy as np

from .._rivet import (
    _AnnotatedSample,
    _StructuredPipeline,
    _VideoSample,
)
from .._rivet import (
    mix_batch as _mix_batch,
)
from .._rivet import (
    temporal_subsample as _temporal_subsample,
)
from .transforms import Transform


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _labels(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 1:
        if array.size == 0:
            return np.asarray(array, dtype=np.int64)
        if array.dtype.kind not in "iu":
            raise ValueError("index labels must contain integers")
        if (
            array.dtype.kind == "u"
            and array.size
            and array.max() > np.iinfo(np.int64).max
        ):
            raise ValueError("labels exceed int64 range")
        return np.asarray(array, dtype=np.int64)
    if array.ndim == 2:
        return np.asarray(array, dtype=np.float32)
    raise ValueError("labels must have shape [B] or [B, num_classes]")


class MixUp:
    """Native MixUp over NumPy batches, returning an image batch dictionary.

    Pairing rolls by one along B. One Beta(alpha, alpha) draw is shared by
    images and labels. Images must be float32. Labels are int64 [B] (requiring
    num_classes) or float32 [B, C]. Random draws depend on seed, epoch and
    batch_index, never on Python/Torch RNG state.
    """

    def __init__(self, alpha: float = 1.0, num_classes: int | None = None) -> None:
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = float(alpha)
        self.num_classes = (
            None
            if num_classes is None
            else _positive_integer(num_classes, "num_classes")
        )

    def __call__(
        self,
        images: np.ndarray,
        labels: Any,
        *,
        layout: str = "NHWC",
        seed: int = 0,
        epoch: int = 0,
        batch_index: int = 0,
        dlpack: bool = False,
    ) -> dict[str, Any]:
        return _mix_batch(
            np.asarray(images),
            _labels(labels),
            self.num_classes,
            self.alpha,
            isinstance(self, CutMix),
            layout,
            seed,
            epoch,
            batch_index,
            dlpack,
        )


class CutMix(MixUp):
    """Native CutMix, accepting uint8/float32 images and using actual patch area.

    The coefficient's Beta sample determines a rectangle centered on a random
    pixel and clipped to the canvas. Labels use the clipped rectangle area.
    See MixUp for pairing, soft-label and random-context conventions.
    """


class AnnotatedSample:
    """Decoded image with aligned instance fields, owned by the native runtime.

    Boxes are float32 [N,4] in xyxy/xywh/cxcywh edge coordinates, labels are
    int64 [N], masks are uint8/int64 [N,H,W] (instances) or [H,W]
    (semantic segmentation), keypoints are float32 [N,K,2]. Instance fields
    share N; semantic maps are not filtered by sanitize. N=0 is supported. Input NumPy views
    (including negative strides) are copied once at construction. Exported
    arrays are read-only and retain their native owner.
    """

    def __init__(
        self,
        image: np.ndarray,
        *,
        boxes: Any = None,
        labels: Any = None,
        masks: Any = None,
        keypoints: Any = None,
        box_format: str = "xyxy",
        layout: str = "HWC",
    ) -> None:
        label_array = None if labels is None else _labels(labels)
        if label_array is not None and label_array.ndim != 1:
            raise ValueError("instance labels must have shape [N]")
        box_array = None if boxes is None else np.asarray(boxes, dtype=np.float32)
        if box_array is not None:
            if box_array.ndim == 1 and box_array.size == 0:
                box_array = box_array.reshape(0, 4)
            if box_array.ndim != 2 or box_array.shape[1] != 4:
                raise ValueError("boxes must have shape [N,4]")
        self._inner = _AnnotatedSample(
            np.asarray(image),
            box_array,
            label_array,
            None if masks is None else np.asarray(masks),
            None if keypoints is None else np.asarray(keypoints, dtype=np.float32),
            box_format,
            layout,
        )

    @classmethod
    def _from_inner(cls, inner: _AnnotatedSample) -> AnnotatedSample:
        out = cls.__new__(cls)
        out._inner = inner
        return out

    def to_dict(self, *, dlpack: bool = False) -> dict[str, Any]:
        """Export image/targets and canvas, format, shape and dtype metadata."""
        return self._inner.to_dict(dlpack)

    def apply(
        self,
        transform: Transform,
        *,
        seed: int = 0,
        epoch: int = 0,
        sample_index: int = 0,
    ) -> AnnotatedSample:
        """Apply one shared geometric plan to image and every target field."""
        return self._from_inner(
            self._inner.apply(transform._inner, seed, epoch, sample_index)
        )


class StructuredPipeline:
    """Lazy native pipeline over decoded AnnotatedSample objects.

    Geometry uses one sampled plan per source identity. Masks always use
    nearest-neighbor interpolation and zero constant fill. Boxes are clamped
    after crop/warp; invalid instances remain until explicit sanitize.
    Batches contain stacked images and a ragged list of target dictionaries.
    Worker count and batch size do not change per-source random decisions.
    """

    def __init__(self, samples: Iterable[AnnotatedSample]) -> None:
        self._inner = _StructuredPipeline([sample._inner for sample in samples])

    @classmethod
    def _from_inner(cls, inner: _StructuredPipeline) -> StructuredPipeline:
        out = cls.__new__(cls)
        out._inner = inner
        return out

    def lambda_transform(
        self, image=None, *, mask=None, bboxes=None, keypoints=None, labels=None,
        probability: float = 1.0,
    ) -> StructuredPipeline:
        """Apply optional per-target callbacks at this position in the transform.

        Callbacks receive a read-only NumPy array and a shared per-sample
        seed keyword. Return an array with the same shape and dtype.
        Calls may run on loader workers. Use the seed for reproducible sampling.
        """
        return self.compose(Transform().lambda_transform(
            image, mask=mask, bboxes=bboxes, keypoints=keypoints, labels=labels, probability=probability,
        ))

    def compose(self, transform: Transform) -> StructuredPipeline:
        return self._from_inner(self._inner.compose(transform._inner))

    def convert_bounding_box_format(self, format: str) -> StructuredPipeline:
        return self._from_inner(self._inner.convert_bounding_box_format(format))

    def clamp_bounding_boxes(self) -> StructuredPipeline:
        return self._from_inner(self._inner.clamp_bounding_boxes())

    def clamp_keypoints(self) -> StructuredPipeline:
        """Clamp keypoints to the first and last pixel centers on each axis."""
        return self._from_inner(self._inner.clamp_keypoints())

    def sanitize_keypoints(self) -> StructuredPipeline:
        """Drop instances with any out-of-canvas keypoint and their aligned fields."""
        return self._from_inner(self._inner.sanitize_keypoints())

    def sanitize_bounding_boxes(
        self,
        min_size: float = 1.0,
        min_area: float = 1.0,
    ) -> StructuredPipeline:
        """Remove invalid boxes and corresponding labels, masks and keypoints."""
        return self._from_inner(self._inner.sanitize_bounding_boxes(min_size, min_area))

    def bbox_subset_safe_random_crop(
        self,
        subset_fraction_range: tuple[float, float] = (0.5, 1.0),
        erosion_rate: float = 0.0,
        aspect_ratio_range: tuple[float, float] = (0.5, 2.0),
    ) -> StructuredPipeline:
        """Crop around a seeded subset of visible boxes.

        At zero erosion the selected boxes fit completely. Other boxes
        are clipped or removed with their associated annotations. Aspect
        is height divided by width. If no feasible integer crop exists,
        keep the full image. Empty samples use the all-box crop fallback.
        """
        return self._from_inner(self._inner.bbox_subset_safe_random_crop(
            subset_fraction_range, erosion_rate, aspect_ratio_range
        ))

    def constrained_coarse_dropout(
        self,
        num_holes_range: tuple[int, int] = (1, 1),
        hole_height_range: tuple[float, float] = (0.1, 0.1),
        hole_width_range: tuple[float, float] = (0.1, 0.1),
        *,
        mask_indices: Iterable[int] | None = None,
        bbox_labels: Iterable[int] | None = None,
        fill: float = 0,
        fill_mask: int | None = None,
    ) -> StructuredPipeline:
        """Sample rectangular holes around matching mask components or boxes.

        Mask IDs are semantic values or zero-based instance planes. Masks
        take precedence when available. Hole sizes are fractions of box
        dimensions or the square root of each mask component's area.
        The same sampled hole count is used for every matching object.
        """
        return self._from_inner(self._inner.constrained_coarse_dropout(
            num_holes_range, hole_height_range, hole_width_range,
            mask_indices=None if mask_indices is None else list(mask_indices),
            bbox_labels=None if bbox_labels is None else list(bbox_labels),
            fill=fill, fill_mask=fill_mask,
        ))

    def coarse_dropout(
        self, holes: tuple[int, int] = (1, 4), *,
        hole_height: tuple[int, int] = (4, 8), hole_width: tuple[int, int] = (4, 8),
        fill: float = 0, fill_mask: int | None = None, min_visibility: float = 0,
    ) -> StructuredPipeline:
        """Erase sampled rectangles and optionally fill corresponding mask pixels.

        Remove boxes below the visible pixel fraction and their aligned targets.
        A completely occluded box is removed even at min_visibility=0.
        """
        return self._from_inner(self._inner.coarse_dropout(
            holes, hole_height=hole_height, hole_width=hole_width, fill=fill,
            fill_mask=fill_mask, min_visibility=min_visibility,
        ))

    def grid_dropout(
        self, unit_size: int, *, ratio: float = 0.5, fill: float = 0,
        fill_mask: int | None = None, min_visibility: float = 0,
    ) -> StructuredPipeline:
        """Erase periodic square holes, optionally filling the same mask pixels.

        The visibility rule matches coarse_dropout.
        """
        return self._from_inner(self._inner.grid_dropout(
            unit_size, ratio=ratio, fill=fill, fill_mask=fill_mask,
            min_visibility=min_visibility,
        ))

    def copy_and_paste(
        self,
        donors: Iterable[AnnotatedSample | tuple[AnnotatedSample, np.ndarray]],
        *,
        scale_range: tuple[float, float] = (1, 1),
        min_visibility_after_paste: float = 0.05,
        min_paste_area: int = 1,
        blend_mode: str = "hard",
        blend_sigma_range: tuple[float, float] = (1, 3),
    ) -> StructuredPipeline:
        """Paste donor instances at seeded positions and update annotations.

        Instance masks or boxes define footprints. Optional donor tuples
        supply a semantic map to update semantic targets. Objects shrink
        to fit, then sample the scale multiplier. Gaussian blending softens
        the stamp inside its crop, while annotation visibility uses the binary
        footprint. Nonsemantic outputs contain binary instance planes.
        """
        layers = [
            (donor._inner, None) if isinstance(donor, AnnotatedSample)
            else (donor[0]._inner, np.asarray(donor[1]))
            for donor in donors
        ]
        return self._from_inner(self._inner.copy_and_paste(
            layers, scale_range=scale_range,
            min_visibility_after_paste=min_visibility_after_paste, min_paste_area=min_paste_area,
            blend_mode=blend_mode, blend_sigma_range=blend_sigma_range,
        ))

    def mosaic(
        self,
        donors: Iterable[AnnotatedSample],
        cell_shape: tuple[int, int],
        *,
        grid_yx: tuple[int, int] = (2, 2),
        target_size: tuple[int, int] | None = None,
        fit_mode: str = "cover",
        center_range: tuple[float, float] = (0.3, 0.7),
        interpolation: str = "bilinear",
        fill: float = 0,
        fill_mask: int = 0,
    ) -> StructuredPipeline:
        """Combine the input and seeded donors in a grid of (height, width) cells.

        Donors are sampled without replacement. The input fills any remaining
        cells. Cover crops oversize tiles and contain pads undersize tiles.
        Optional target_size crops the canvas at a seeded position. Instance
        fields are concatenated, and semantic class IDs are preserved.
        """
        return self._from_inner(self._inner.mosaic(
            [donor._inner for donor in donors], cell_shape, grid_yx=grid_yx,
            target_size=target_size, fit_mode=fit_mode, center_range=center_range,
            interpolation=interpolation, fill=fill, fill_mask=fill_mask,
        ))

    def overlay_elements(
        self, elements: Iterable[dict[str, Any]], min_visibility: float = 0
    ) -> StructuredPipeline:
        """Paste decoded HWC overlays in order with optional binary masks.

        Each element has image and optional mask, XY pixel offset or normalized
        XYXY bbox, and semantic mask_id. A bbox resizes the image and mask by
        nearest sampling. Missing placement is seeded per image. Occluded
        instance masks are cleared in the overlay region, and boxes below
        min_visibility are removed with their aligned annotations.
        """
        layers = []
        for element in elements:
            image = np.asarray(element["image"])
            if image.ndim == 2:
                image = image[..., None]
            mask = element.get("mask")
            if mask is not None:
                mask = (np.asarray(mask) != 0).astype(np.uint8)
            layers.append((image, mask, element.get("offset"), element.get("bbox"), element.get("mask_id")))
        return self._from_inner(self._inner.overlay_elements(layers, min_visibility))

    def guided_coarse_dropout(
        self,
        region: np.ndarray,
        *,
        protected_bbox_labels: Iterable[int] = (),
        protection_margin: float = 0,
        num_holes_range: tuple[int, int] = (1, 1),
        hole_height_range: tuple[float, float] = (0.05, 0.2),
        hole_width_range: tuple[float, float] = (0.05, 0.2),
        fill: float = 0,
        fill_mask: int | None = None,
        min_visibility: float = 0,
    ) -> StructuredPipeline:
        """Erase holes inside a binary guide and outside protected boxes.

        Supply H×W for a shared guide or N×H×W for guides in source order.
        Guide dimensions match the images at this stage. Hole size is a
        fraction of image dimensions, and box margins are relative to box size.
        Optional mask fill follows the same coverage as the image. Boxes
        below min_visibility are removed with their aligned annotations.
        """
        region = np.asarray(region)
        if not np.all((region == 0) | (region == 1)):
            raise ValueError("GuidedCoarseDropout region must be binary")
        return self._from_inner(self._inner.guided_coarse_dropout(
            region.astype(np.uint8, copy=False),
            protected_bbox_labels=list(protected_bbox_labels),
            protection_margin=protection_margin, num_holes_range=num_holes_range,
            hole_height_range=hole_height_range, hole_width_range=hole_width_range,
            fill=fill, fill_mask=fill_mask, min_visibility=min_visibility,
        ))

    def mask_dropout(
        self,
        max_objects_range: tuple[int, int] = (1, 1),
        *,
        fill: float = 0,
        fill_mask: int = 0,
    ) -> StructuredPipeline:
        """Erase sampled nonzero mask IDs or instance planes and sync targets.

        Instance planes selected for erasure are removed with their aligned
        annotations. Surviving masks use fill_mask in the erased region.
        """
        return self._from_inner(self._inner.mask_dropout(
            max_objects_range, fill=fill, fill_mask=fill_mask
        ))

    def crop_non_empty_mask_if_exists(
        self,
        width: int,
        height: int,
        *,
        ignore_values: Iterable[int] = (),
        ignore_channels: Iterable[int] = (),
    ) -> StructuredPipeline:
        """Crop around an eligible mask pixel, or crop uniformly without one.

        Zero and ignore_values are skipped. For instance masks, ignore_channels
        skips specified planes during sampling. Indices are zero-based.
        """
        return self._from_inner(self._inner.crop_non_empty_mask_if_exists(
            _positive_integer(width, "width"), _positive_integer(height, "height"),
            ignore_values=list(ignore_values), ignore_channels=list(ignore_channels),
        ))

    def random_crop_near_bbox(
        self,
        max_part_shift: tuple[float, float] = (0, 0.3),
        *,
        box_index: int = 0,
        reference_box: tuple[float, float, float, float] | None = None,
    ) -> StructuredPipeline:
        """Jitter each edge of a reference box and crop around it.

        Shift limits are fractions of box height and width, respectively.
        An explicit pixel-space XYXY box overrides the index into each
        sample's annotations. A missing or invisible reference keeps the image.
        """
        return self._from_inner(self._inner.random_crop_near_bbox(
            max_part_shift, box_index=box_index, reference_box=reference_box
        ))

    def bbox_safe_random_crop(self, erosion_rate: float = 0.0) -> StructuredPipeline:
        """Sample a crop containing the union of visible boxes at zero erosion.

        Erosion shrinks each box around its center before taking the union.
        With no visible boxes, zero erosion keeps the full image. A positive
        erosion rate allows a smaller random crop.
        """
        return self._from_inner(self._inner.bbox_safe_random_crop(erosion_rate))

    def random_sized_bbox_safe_crop(
        self, width: int, height: int, *, erosion_rate: float = 0.0,
        interpolation: str = "bilinear",
    ) -> StructuredPipeline:
        """Sample a box-safe crop, then resize it to the given width and height."""
        return self._from_inner(self._inner.random_sized_bbox_safe_crop(
            _positive_integer(width, "width"), _positive_integer(height, "height"),
            erosion_rate=erosion_rate, interpolation=interpolation,
        ))

    def at_least_one_bbox_random_crop(
        self, width: int, height: int, *, erosion_factor: float = 0.0
    ) -> StructuredPipeline:
        """Crop to a fixed size, keeping at least part of one visible box.

        Zero erosion keeps the sampled box fully when its size allows it.
        Erosion of one permits any positive overlap. With no visible boxes,
        crop uniformly over the image. Fully excluded instances are dropped.
        """
        return self._from_inner(
            self._inner.at_least_one_bbox_random_crop(
                _positive_integer(width, "width"),
                _positive_integer(height, "height"),
                erosion_factor=erosion_factor,
            )
        )

    def random_iou_crop(
        self,
        min_scale: float = 0.3,
        max_scale: float = 1.0,
        min_aspect_ratio: float = 0.5,
        max_aspect_ratio: float = 2.0,
        sampler_options: Iterable[float] | None = None,
        trials: int = 40,
        *,
        max_attempts: int = 100,
    ) -> StructuredPipeline:
        """Sample an SSD crop; mark excluded boxes zero for later sanitize.

        After bounded unsuccessful option rounds, retain the original sample.
        This avoids the unbounded retry of impossible upstream configurations.
        """
        return self._from_inner(
            self._inner.random_iou_crop(
                min_scale,
                max_scale,
                min_aspect_ratio,
                max_aspect_ratio,
                None if sampler_options is None else list(sampler_options),
                _positive_integer(trials, "trials"),
                _positive_integer(max_attempts, "max_attempts"),
            )
        )

    def seed(self, seed: int) -> StructuredPipeline:
        return self._from_inner(self._inner.seed(seed))

    def epoch(self, epoch: int) -> StructuredPipeline:
        return self._from_inner(self._inner.epoch(epoch))

    def workers(self, count: int) -> StructuredPipeline:
        return self._from_inner(self._inner.workers(count))

    def shuffle(self) -> StructuredPipeline:
        return self._from_inner(self._inner.shuffle())

    def batch(self, size: int, *, drop_last: bool = False) -> StructuredPipeline:
        return self._from_inner(
            self._inner.batch(_positive_integer(size, "size"), drop_last)
        )

    def execute(self, *, as_numpy: bool = True) -> StructuredDataLoader:
        return StructuredDataLoader(self._inner.execute(), as_numpy)


class StructuredDataLoader:
    def __init__(self, inner: Any, as_numpy: bool) -> None:
        self._inner = inner
        self.as_numpy = as_numpy

    def __iter__(self) -> StructuredDataLoader:
        return self

    def __next__(self) -> dict[str, Any]:
        batch = next(self._inner)
        if not self.as_numpy:
            batch["images"] = batch["images"].tobytes()
            for target in batch["targets"]:
                for name in target["shapes"]:
                    target[name] = target[name].tobytes()
        return batch

    def next_dlpack(self) -> dict[str, Any]:
        batch = self._inner.next_dlpack()
        if batch is None:
            raise StopIteration
        return batch

    def next_torch(self) -> dict[str, Any]:
        import torch

        batch = self.next_dlpack()
        batch["images"] = torch.utils.dlpack.from_dlpack(batch["images"])
        for target in batch["targets"]:
            for name in target["shapes"]:
                target[name] = torch.utils.dlpack.from_dlpack(target[name])
        return batch


class VideoSample:
    """Decoded THWC/TCHW frames with optional nondecreasing float64 timestamps.

    Time is axis 0; labels describe the entire sequence. Uniform subsampling
    selects both endpoint frames, truncates intermediate linspace indices,
    repeats frames when oversampling and preserves timestamps and the label.
    One requested sample selects the first frame. Empty sequences are rejected.
    """

    def __init__(
        self,
        frames: np.ndarray,
        *,
        timestamps: Any = None,
        label: int = 0,
        layout: str = "THWC",
    ) -> None:
        self._inner = _VideoSample(
            np.asarray(frames),
            None if timestamps is None else np.asarray(timestamps, dtype=np.float64),
            label,
            layout,
        )

    def uniform_temporal_subsample(self, num_samples: int) -> VideoSample:
        out = self.__class__.__new__(self.__class__)
        out._inner = self._inner.uniform_temporal_subsample(
            _positive_integer(num_samples, "num_samples")
        )
        return out

    def to_dict(self, *, dlpack: bool = False) -> dict[str, Any]:
        return self._inner.to_dict(dlpack)


def uniform_temporal_subsample(
    video: np.ndarray,
    num_samples: int,
    *,
    temporal_dim: int = -4,
    dlpack: bool = False,
) -> Any:
    """Subsample a NumPy video (including batched prefixes) in native Rust.

    Default axis -4 follows [...,T,C,H,W]. For THWC use temporal_dim=0;
    for NTHWC use temporal_dim=1. Output may be a read-only NumPy view or a
    public DLPack producer. No video file decoder is implied.
    """
    return _temporal_subsample(
        np.asarray(video),
        _positive_integer(num_samples, "num_samples"),
        temporal_dim,
        dlpack,
    )


class UniformTemporalSubsample:
    def __init__(self, num_samples: int, *, temporal_dim: int = -4) -> None:
        self.num_samples = _positive_integer(num_samples, "num_samples")
        self.temporal_dim = temporal_dim

    def __call__(self, video: VideoSample | np.ndarray) -> VideoSample | np.ndarray:
        if isinstance(video, VideoSample):
            if self.temporal_dim not in (0, -4):
                raise ValueError("VideoSample time is axis 0")
            return video.uniform_temporal_subsample(self.num_samples)
        return uniform_temporal_subsample(
            video, self.num_samples, temporal_dim=self.temporal_dim
        )
