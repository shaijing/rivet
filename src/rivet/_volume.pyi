from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

class VolumeSample:
    def __init__(
        self,
        volume: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        keypoints: np.ndarray | None = None,
        label: int = 0,
    ) -> None: ...
    def resize3d(
        self, size: tuple[int, int, int], interpolation: str = "linear"
    ) -> VolumeSample: ...
    def pad3d(
        self,
        padding: int | Iterable[int],
        *,
        fill: float | Iterable[float] = 0,
        fill_mask: int = 0,
    ) -> VolumeSample: ...
    def pad_if_needed3d(
        self,
        min_zyx: tuple[int, int, int] | None = None,
        pad_divisor_zyx: tuple[int, int, int] | None = None,
        *,
        position: str = "center",
        fill: float | Iterable[float] = 0,
        fill_mask: int = 0,
        seed: int = 0,
    ) -> VolumeSample: ...
    def center_crop3d(
        self,
        size: tuple[int, int, int],
        *,
        pad_if_needed: bool = False,
        fill: float | Iterable[float] = 0,
        fill_mask: int = 0,
    ) -> VolumeSample: ...
    def random_crop3d(
        self,
        size: tuple[int, int, int],
        *,
        pad_if_needed: bool = False,
        fill: float | Iterable[float] = 0,
        fill_mask: int = 0,
        seed: int = 0,
    ) -> VolumeSample: ...
    def flip3d(
        self,
        axes: tuple[int, ...] = (0, 1, 2),
        *,
        flip_axes: tuple[int, ...] | None = None,
        seed: int = 0,
    ) -> VolumeSample: ...
    def random_rotate90_3d(
        self,
        axis_pairs: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2)),
        *,
        axis_pair: tuple[int, int] | None = None,
        group_element: str | None = None,
        seed: int = 0,
    ) -> VolumeSample: ...
    def cubic_symmetry(
        self, *, element: int | None = None, seed: int = 0
    ) -> VolumeSample: ...
    def grid_shuffle3d(
        self, grid_zyx: tuple[int, int, int] = (2, 2, 2), *, seed: int = 0
    ) -> VolumeSample: ...
    def coarse_dropout3d(
        self,
        num_holes_range: tuple[int, int] = (1, 1),
        *,
        hole_depth_range: tuple[float, float] = (0.1, 0.2),
        hole_height_range: tuple[float, float] = (0.1, 0.2),
        hole_width_range: tuple[float, float] = (0.1, 0.2),
        fill: float | Iterable[float] = 0,
        fill_mask: int | None = None,
        remove_invisible: bool = True,
        seed: int = 0,
    ) -> VolumeSample: ...
    def anisotropy3d(
        self,
        axes: tuple[int, ...] = (0, 1, 2),
        *,
        num_axes_range: tuple[int, int] = (1, 1),
        downscale_factor_range: tuple[float, float] = (1.5, 4.0),
        antialias: bool = True,
        seed: int = 0,
    ) -> VolumeSample: ...
    def affine3d(
        self,
        *,
        rotate_range: Mapping[str, tuple[float, float]] | None = None,
        scale_range: Mapping[str, tuple[float, float]] | None = None,
        translate_percent_range: Mapping[str, tuple[float, float]] | None = None,
        interpolation: str = "linear",
        border_mode: str = "constant",
        fill: float | Iterable[float] = 0,
        fill_mask: int = 0,
        seed: int = 0,
    ) -> VolumeSample: ...
    def elastic_transform3d(
        self,
        *,
        displacement_range: tuple[float, float] = (0.02, 0.05),
        control_grid_shape: tuple[int, int] = (7, 7),
        interpolation: str = "linear",
        border_mode: str = "constant",
        fill: float | Iterable[float] = 0,
        fill_mask: int = 0,
        seed: int = 0,
    ) -> VolumeSample: ...
    def motion_artifact(
        self,
        *,
        num_events_range: tuple[int, int] = (2, 2),
        rotate_range: tuple[float, float] = (-5.0, 5.0),
        translate_percent_range: tuple[float, float] = (-0.02, 0.02),
        axis: int = 2,
        interpolation: str = "linear",
        seed: int = 0,
    ) -> VolumeSample: ...
    def ghosting_artifact(
        self,
        num_ghosts_range: tuple[int, int] = (2, 4),
        *,
        intensity_range: tuple[float, float] = (0.1, 0.5),
        axis: int = 2,
        restore_range: tuple[float, float] = (0.02, 0.08),
        seed: int = 0,
    ) -> VolumeSample: ...
    def k_space_spike_noise(
        self,
        num_spikes_range: tuple[int, int] = (1, 5),
        *,
        intensity_range: tuple[float, float] = (0.1, 0.5),
        per_channel: bool = False,
        seed: int = 0,
    ) -> VolumeSample: ...
    def he_stain(
        self,
        *,
        method: str = "random_preset",
        preset: str | None = None,
        stain_matrix: ArrayLike | None = None,
        intensity_scale_range: tuple[float, float] = (0.7, 1.3),
        intensity_shift_range: tuple[float, float] = (-0.2, 0.2),
        augment_background: bool = False,
        residual_mode: str = "project",
        seed: int = 0,
    ) -> VolumeSample: ...
    def gibbs_ringing(
        self,
        retained_fraction_range: tuple[float, float] = (0.5, 0.9),
        *,
        seed: int = 0,
    ) -> VolumeSample: ...
    def bias_field(
        self,
        *,
        std_range: tuple[float, float] = (0.0, 0.5),
        scale_range: tuple[float, float] = (0.025, 0.025),
        per_channel: bool = False,
        seed: int = 0,
    ) -> VolumeSample: ...
    def rician_noise(
        self,
        std_range: tuple[float, float] = (0.05, 0.15),
        *,
        per_channel: bool = False,
        seed: int = 0,
    ) -> VolumeSample: ...
    def lambda_transform(
        self,
        volume: Callable[..., Any] | None = None,
        *,
        mask: Callable[..., Any] | None = None,
        keypoints: Callable[..., Any] | None = None,
        probability: float = 1.0,
        seed: int = 0,
    ) -> VolumeSample: ...
    def random_resized_crop3d(
        self,
        size: tuple[int, int, int],
        *,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: float | None = 4 / 3,
        interpolation: str = "linear",
        sampling_method: str = "standard",
        seed: int = 0,
    ) -> VolumeSample: ...
    def to_dict(self) -> dict[str, Any]: ...
