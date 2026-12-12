from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from ._transforms import Transform

class MixUp:
    alpha: float
    num_classes: int | None
    def __init__(self, alpha: float = 1.0, num_classes: int | None = None) -> None: ...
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
    ) -> dict[str, Any]: ...

class CutMix(MixUp): ...

class AnnotatedSample:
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
    ) -> None: ...
    def to_dict(self, *, dlpack: bool = False) -> dict[str, Any]: ...
    def apply(
        self,
        transform: Transform,
        *,
        seed: int = 0,
        epoch: int = 0,
        sample_index: int = 0,
    ) -> AnnotatedSample: ...

class StructuredPipeline:
    def __init__(self, samples: Iterable[AnnotatedSample]) -> None: ...
    def lambda_transform(
        self,
        image: Callable[..., Any] | None = None,
        *,
        mask: Callable[..., Any] | None = None,
        bboxes: Callable[..., Any] | None = None,
        keypoints: Callable[..., Any] | None = None,
        labels: Callable[..., Any] | None = None,
        probability: float = 1.0,
    ) -> StructuredPipeline: ...
    def compose(self, transform: Transform) -> StructuredPipeline: ...
    def convert_bounding_box_format(self, format: str) -> StructuredPipeline: ...
    def clamp_bounding_boxes(self) -> StructuredPipeline: ...
    def clamp_keypoints(self) -> StructuredPipeline: ...
    def sanitize_keypoints(self) -> StructuredPipeline: ...
    def sanitize_bounding_boxes(
        self, min_size: float = 1.0, min_area: float = 1.0
    ) -> StructuredPipeline: ...
    def bbox_subset_safe_random_crop(
        self,
        subset_fraction_range: tuple[float, float] = (0.5, 1.0),
        erosion_rate: float = 0.0,
        aspect_ratio_range: tuple[float, float] = (0.5, 2.0),
    ) -> StructuredPipeline: ...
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
    ) -> StructuredPipeline: ...
    def coarse_dropout(
        self,
        holes: tuple[int, int] = (1, 4),
        *,
        hole_height: tuple[int, int] = (4, 8),
        hole_width: tuple[int, int] = (4, 8),
        fill: float = 0,
        fill_mask: int | None = None,
        min_visibility: float = 0,
    ) -> StructuredPipeline: ...
    def grid_dropout(
        self,
        unit_size: int,
        *,
        ratio: float = 0.5,
        fill: float = 0,
        fill_mask: int | None = None,
        min_visibility: float = 0,
    ) -> StructuredPipeline: ...
    def copy_and_paste(
        self,
        donors: Iterable[AnnotatedSample | tuple[AnnotatedSample, np.ndarray]],
        *,
        scale_range: tuple[float, float] = (1, 1),
        min_visibility_after_paste: float = 0.05,
        min_paste_area: int = 1,
        blend_mode: str = "hard",
        blend_sigma_range: tuple[float, float] = (1, 3),
    ) -> StructuredPipeline: ...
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
    ) -> StructuredPipeline: ...
    def overlay_elements(
        self, elements: Iterable[dict[str, Any]], min_visibility: float = 0
    ) -> StructuredPipeline: ...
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
    ) -> StructuredPipeline: ...
    def mask_dropout(
        self,
        max_objects_range: tuple[int, int] = (1, 1),
        *,
        fill: float = 0,
        fill_mask: int = 0,
    ) -> StructuredPipeline: ...
    def crop_non_empty_mask_if_exists(
        self,
        width: int,
        height: int,
        *,
        ignore_values: Iterable[int] = (),
        ignore_channels: Iterable[int] = (),
    ) -> StructuredPipeline: ...
    def random_crop_near_bbox(
        self,
        max_part_shift: tuple[float, float] = (0, 0.3),
        *,
        box_index: int = 0,
        reference_box: tuple[float, float, float, float] | None = None,
    ) -> StructuredPipeline: ...
    def bbox_safe_random_crop(
        self, erosion_rate: float = 0.0
    ) -> StructuredPipeline: ...
    def random_sized_bbox_safe_crop(
        self,
        width: int,
        height: int,
        *,
        erosion_rate: float = 0.0,
        interpolation: str = "bilinear",
    ) -> StructuredPipeline: ...
    def at_least_one_bbox_random_crop(
        self, width: int, height: int, *, erosion_factor: float = 0.0
    ) -> StructuredPipeline: ...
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
    ) -> StructuredPipeline: ...
    def seed(self, seed: int) -> StructuredPipeline: ...
    def epoch(self, epoch: int) -> StructuredPipeline: ...
    def workers(self, count: int) -> StructuredPipeline: ...
    def shuffle(self) -> StructuredPipeline: ...
    def batch(self, size: int, *, drop_last: bool = False) -> StructuredPipeline: ...
    def execute(self, *, as_numpy: bool = True) -> StructuredDataLoader: ...

class StructuredDataLoader:
    as_numpy: bool
    def __init__(self, inner: Any, as_numpy: bool) -> None: ...
    def __iter__(self) -> StructuredDataLoader: ...
    def __next__(self) -> dict[str, Any]: ...
    def next_dlpack(self) -> dict[str, Any]: ...
    def next_torch(self) -> dict[str, Any]: ...

class VideoSample:
    def __init__(
        self,
        frames: np.ndarray,
        *,
        timestamps: Any = None,
        label: int = 0,
        layout: str = "THWC",
    ) -> None: ...
    def uniform_temporal_subsample(self, num_samples: int) -> VideoSample: ...
    def to_dict(self, *, dlpack: bool = False) -> dict[str, Any]: ...

def uniform_temporal_subsample(
    video: np.ndarray, num_samples: int, *, temporal_dim: int = -4, dlpack: bool = False
) -> Any: ...

class UniformTemporalSubsample:
    num_samples: int
    temporal_dim: int
    def __init__(self, num_samples: int, *, temporal_dim: int = -4) -> None: ...
    def __call__(self, video: VideoSample | np.ndarray) -> VideoSample | np.ndarray: ...
