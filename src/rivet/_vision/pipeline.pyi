import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from numpy.typing import ArrayLike, NDArray

from .._data.loader import DataLoader
from .transforms import Transform

class Pipeline:
    as_numpy: bool
    def __init__(self, inner: object, *, as_numpy: bool = True) -> None: ...
    def decode_image(self) -> Pipeline: ...
    def resize(
        self,
        width: int,
        height: int | None = None,
        interpolation: str = "bilinear",
        *,
        max_size: int | None = None,
    ) -> Pipeline: ...
    def crop(self, x: int, y: int, width: int, height: int) -> Pipeline: ...
    def five_crop(self, width: int, height: int) -> Pipeline: ...
    def ten_crop(
        self, width: int, height: int, *, vertical_flip: bool = False
    ) -> Pipeline: ...
    def random_scale(
        self,
        scale_range: tuple[float, float] | dict[str, tuple[float, float]] = (-0.1, 0.1),
        interpolation: str = "bilinear",
    ) -> Pipeline: ...
    def longest_max_size(
        self,
        max_size: int | Iterable[int] | None = None,
        *,
        max_size_hw: tuple[int | None, int | None] | None = None,
        interpolation: str = "bilinear",
    ) -> Pipeline: ...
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
    ) -> Pipeline: ...
    def random_crop_from_borders(
        self,
        crop_left: float = 0.1,
        crop_right: float = 0.1,
        crop_top: float = 0.1,
        crop_bottom: float = 0.1,
    ) -> Pipeline: ...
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
    ) -> Pipeline: ...
    def center_crop(self, width: int, height: int) -> Pipeline: ...
    def pad(
        self,
        padding: int,
        fill: float | Iterable[float] = 0.0,
        padding_mode: str = "constant",
    ) -> Pipeline: ...
    def pad_with_sides(
        self,
        left: int,
        top: int,
        right: int,
        bottom: int,
        fill: float | Iterable[float] = 0.0,
        padding_mode: str = "constant",
    ) -> Pipeline: ...
    def auto_augment(
        self, policy: str = "imagenet", interpolation: str = "nearest", fill: int = 0
    ) -> Pipeline: ...
    def rand_augment(
        self,
        num_ops: int = 2,
        magnitude: int = 9,
        num_magnitude_bins: int = 31,
        interpolation: str = "nearest",
        fill: int = 0,
    ) -> Pipeline: ...
    def trivial_augment_wide(
        self,
        num_magnitude_bins: int = 31,
        interpolation: str = "nearest",
        fill: int = 0,
    ) -> Pipeline: ...
    def augmix(
        self,
        severity: int = 3,
        mixture_width: int = 3,
        chain_depth: int = -1,
        alpha: float = 1.0,
        all_ops: bool = True,
        interpolation: str = "bilinear",
        fill: int = 0,
    ) -> Pipeline: ...
    def to_tensor(self) -> Pipeline: ...
    def pil_to_tensor(self) -> Pipeline: ...
    def linear_transform(
        self, matrix: Iterable[Iterable[float]], mean: Iterable[float]
    ) -> Pipeline: ...
    def saturation(self, factor: float) -> Pipeline: ...
    def gamma(self, gamma: float, gain: float = 1.0) -> Pipeline: ...
    def affine(
        self,
        angle: float,
        translate: Iterable[float] | None = None,
        scale: float = 1.0,
        shear: float | Iterable[float] | None = None,
        interpolation: str = "nearest",
        fill: int | Iterable[int] = 0,
        center: Iterable[float] | None = None,
    ) -> Pipeline: ...
    def erase(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        value: float | Iterable[float] = 0.0,
    ) -> Pipeline: ...
    def resized_crop(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        out_width: int,
        out_height: int,
        interpolation: str = "bilinear",
    ) -> Pipeline: ...
    def random_rotation(
        self,
        degrees: float | Iterable[float],
        interpolation: str = "nearest",
        expand: bool = False,
        fill: int | Iterable[int] = 0,
        center: Iterable[float] | None = None,
    ) -> Pipeline: ...
    def random_gaussian_blur(
        self,
        kernel_size: int | Iterable[int],
        sigma: float | Iterable[float] | None = None,
    ) -> Pipeline: ...
    def random_vertical_flip(self, probability: float = 0.5) -> Pipeline: ...
    def random_invert(self, probability: float = 0.5) -> Pipeline: ...
    def random_posterize(self, bits: int, probability: float = 0.5) -> Pipeline: ...
    def random_solarize(self, threshold: int, probability: float = 0.5) -> Pipeline: ...
    def random_adjust_sharpness(
        self, factor: float, probability: float = 0.5
    ) -> Pipeline: ...
    def random_autocontrast(self, probability: float = 0.5) -> Pipeline: ...
    def random_equalize(self, probability: float = 0.5) -> Pipeline: ...
    def horizontal_flip(self) -> Pipeline: ...
    def vertical_flip(self) -> Pipeline: ...
    def random_crop(
        self,
        width: int,
        height: int,
        padding: int | Sequence[int] = 0,
        *,
        pad_if_needed: bool = False,
        fill: float | Sequence[float] = 0,
        padding_mode: str = "constant",
    ) -> Pipeline: ...
    def random_sized_crop(
        self,
        min_max_height: tuple[int, int],
        size: tuple[int, int],
        w2h_ratio: float = 1.0,
        interpolation: str = "bilinear",
    ) -> Pipeline: ...
    def random_resized_crop(self, width: int, height: int) -> Pipeline: ...
    def random_resized_crop_with_options(
        self,
        width: int,
        height: int,
        scale: Iterable[float] | None = None,
        ratio: Iterable[float] | None = None,
        interpolation: str = "bilinear",
    ) -> Pipeline: ...
    def random_horizontal_flip(self, probability: float = 0.5) -> Pipeline: ...
    def brightness(self, value: float) -> Pipeline: ...
    def contrast(self, value: float) -> Pipeline: ...
    def color_jitter(
        self,
        brightness: float = 0.0,
        contrast: float = 0.0,
        hue: float = 0.0,
        saturation: float = 0.0,
    ) -> Pipeline: ...
    def lambda_transform(
        self,
        image: Callable[..., Any] | None = None,
        *,
        mask: Callable[..., Any] | None = None,
        bboxes: Callable[..., Any] | None = None,
        keypoints: Callable[..., Any] | None = None,
        labels: Callable[..., Any] | None = None,
        probability: float = 1.0,
    ) -> Pipeline: ...
    def compose(self, sequence: Transform) -> Pipeline: ...
    def random_apply(self, probability: float, sequence: Transform) -> Pipeline: ...
    def random_choice(
        self, choices: Iterable[Transform], p: Iterable[float] | None = None
    ) -> Pipeline: ...
    def random_order(self, sequence: Transform) -> Pipeline: ...
    def invert(self) -> Pipeline: ...
    def posterize(self, bits: int) -> Pipeline: ...
    def solarize(self, threshold: int) -> Pipeline: ...
    def autocontrast(self) -> Pipeline: ...
    def equalize(self) -> Pipeline: ...
    def sharpness(self, amount: float) -> Pipeline: ...
    def gaussian_blur(
        self,
        sigma: float | Iterable[float],
        kernel_size: int | Iterable[int] | None = None,
    ) -> Pipeline: ...
    def hue(self, factor: float) -> Pipeline: ...
    def grayscale(self, num_output_channels: int = 1) -> Pipeline: ...
    def random_grayscale(
        self, probability: float = 0.1, num_output_channels: int = 3
    ) -> Pipeline: ...
    def random_erasing(
        self,
        probability: float = 0.5,
        *,
        scale: Iterable[float] | None = None,
        ratio: Iterable[float] | None = None,
        value: float | Iterable[float] | str = 0.0,
    ) -> Pipeline: ...
    def random_erasing_with_options(
        self,
        probability: float = 0.5,
        scale: Iterable[float] | None = None,
        ratio: Iterable[float] | None = None,
        value: float | Iterable[float] | str = 0.0,
    ) -> Pipeline: ...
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
    ) -> Pipeline: ...
    def fda(
        self, references: Iterable[NDArray], beta_range: tuple[float, float] = (0, 0.1)
    ) -> Pipeline: ...
    def pixel_distribution_adaptation(
        self,
        references: Iterable[NDArray],
        blend_range: tuple[float, float] = (0.25, 1.0),
        transform_type: str = "pca",
    ) -> Pipeline: ...
    def histogram_matching(
        self,
        references: Iterable[NDArray],
        blend_range: tuple[float, float] = (0.5, 1.0),
    ) -> Pipeline: ...
    def water_refraction(
        self,
        amplitude_range: tuple[float, float] = (0.01, 0.05),
        wavelength_range: tuple[float, float] = (0.05, 0.2),
        num_waves_range: tuple[int, int] = (3, 7),
        *,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline: ...
    def random_grid_shuffle(self, grid: tuple[int, int] = (3, 3)) -> Pipeline: ...
    def pixel_spread(
        self,
        radius: int = 2,
        *,
        padding_mode: str = "reflect",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline: ...
    def thin_plate_spline(
        self,
        scale_range: tuple[float, float] = (0.2, 0.4),
        num_control_points: int = 4,
        *,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline: ...
    def grid_elastic_deform(
        self,
        num_grid_xy: tuple[int, int],
        magnitude: int,
        *,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline: ...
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
    ) -> Pipeline: ...
    def grid_distortion(
        self,
        num_steps: int = 5,
        distort_range: tuple[float, float] = (-0.3, 0.3),
        *,
        normalized: bool = True,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline: ...
    def optical_distortion(
        self,
        distort_range: tuple[float, float] = (-0.05, 0.05),
        mode: str = "camera",
        *,
        interpolation: str = "bilinear",
        fill: int = 0,
        fill_mask: int = 0,
    ) -> Pipeline: ...
    def superpixels(
        self,
        p_replace_range: tuple[float, float] = (0.1, 0.3),
        n_segments_range: tuple[int, int] = (15, 120),
        max_size: int | None = 128,
    ) -> Pipeline: ...
    def morphological(
        self, scale: int | tuple[int, int] = (2, 3), operation: str = "dilation"
    ) -> Pipeline: ...
    def safe_rotate(
        self,
        angle_range: tuple[float, float] = (-90, 90),
        *,
        interpolation: str = "bilinear",
        fill: int | Iterable[int] = 0,
        fill_mask: int = 0,
    ) -> Pipeline: ...
    def square_symmetry(self, group_element: str | None = None) -> Pipeline: ...
    def d4(self, group_element: str | None = None) -> Pipeline: ...
    def random_rotate90(self) -> Pipeline: ...
    def transpose(self) -> Pipeline: ...
    def channel_swap(self, channel_order: Iterable[int] = (2, 1, 0)) -> Pipeline: ...
    def permute_channels(self, permutation: Iterable[int]) -> Pipeline: ...
    def random_channel_permutation(self) -> Pipeline: ...
    def random_photometric_distort(
        self,
        brightness: Iterable[float] = (0.875, 1.125),
        contrast: Iterable[float] = (0.5, 1.5),
        saturation: Iterable[float] = (0.5, 1.5),
        hue: Iterable[float] = (-0.05, 0.05),
        probability: float = 0.5,
    ) -> Pipeline: ...
    def random_resize(
        self, min_size: int, max_size: int, interpolation: str = "bilinear"
    ) -> Pipeline: ...
    def random_shortest_size(
        self,
        min_size: int | Iterable[int],
        max_size: int | None = None,
        interpolation: str = "bilinear",
    ) -> Pipeline: ...
    def scale_jitter(
        self,
        width: int,
        height: int,
        scale_range: Iterable[float] = (0.1, 2.0),
        interpolation: str = "bilinear",
    ) -> Pipeline: ...
    def random_zoom_out(
        self,
        fill: float | Iterable[float] = 0.0,
        side_range: Iterable[float] = (1.0, 4.0),
        probability: float = 0.5,
    ) -> Pipeline: ...
    def gaussian_noise(
        self, mean: float = 0.0, sigma: float = 0.1, clip: bool = True
    ) -> Pipeline: ...
    def letterbox(
        self,
        width: int,
        height: int,
        *,
        interpolation: str = "bilinear",
        fill: float = 0.0,
        mask_fill: int = 0,
    ) -> Pipeline: ...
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
    ) -> Pipeline: ...
    def multiplicative_noise(
        self,
        multiplier: tuple[float, float] = (0.9, 1.1),
        *,
        per_channel: bool = False,
        elementwise: bool = False,
    ) -> Pipeline: ...
    def random_sun_flare(
        self,
        flare_roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.5),
        angle_range: tuple[float, float] = (0.0, 1.0),
        num_flare_circles_range: tuple[int, int] = (6, 10),
        src_radius: int = 400,
        src_color: tuple[int, int, int] = (255, 255, 255),
        physics_based: bool = False,
    ) -> Pipeline: ...
    def lens_flare(
        self,
        flare_roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.5),
        num_ghosts_range: tuple[int, int] = (3, 7),
        intensity_range: tuple[float, float] = (0.3, 0.7),
        num_rays_range: tuple[int, int] = (4, 8),
        bloom_range: tuple[float, float] = (0.01, 0.05),
    ) -> Pipeline: ...
    def random_brightness_contrast(
        self,
        brightness_range: tuple[float, float] = (-0.2, 0.2),
        contrast_range: tuple[float, float] = (-0.2, 0.2),
        *,
        brightness_by_max: bool = False,
        ensure_safe_output: bool = False,
    ) -> Pipeline: ...
    def hue_saturation_value(
        self,
        hue_shift_range: tuple[float, float] = (-20, 20),
        sat_shift_range: tuple[float, float] = (-30, 30),
        val_shift_range: tuple[float, float] = (-20, 20),
    ) -> Pipeline: ...
    def halftone(
        self,
        dot_size_range: tuple[int, int] = (4, 10),
        blend_range: tuple[float, float] = (0.0, 0.5),
    ) -> Pipeline: ...
    def dithering(
        self,
        method: str = "error_diffusion",
        n_colors: int = 2,
        color_mode: str = "grayscale",
        error_diffusion_algorithm: str = "floyd_steinberg",
        bayer_matrix_size: int = 4,
        serpentine: bool = False,
        noise_range: tuple[float, float] = (-0.5, 0.5),
    ) -> Pipeline: ...
    def ringing_overshoot(
        self,
        blur_range: tuple[int, int] = (7, 15),
        cutoff_range: tuple[float, float] = (math.pi / 4, math.pi / 2),
    ) -> Pipeline: ...
    def enhance(
        self, mode: str = "edge", alpha_range: tuple[float, float] = (0.5, 1.0)
    ) -> Pipeline: ...
    def emboss(
        self,
        alpha_range: tuple[float, float] = (0.2, 0.5),
        strength_range: tuple[float, float] = (0.2, 0.7),
    ) -> Pipeline: ...
    def exposure_matching(
        self,
        target_mean_range: tuple[float, float] = (0.3, 0.5),
        gain_range: tuple[float, float] | None = None,
    ) -> Pipeline: ...
    def fancy_pca(self, alpha: float = 0.1) -> Pipeline: ...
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
    ) -> Pipeline: ...
    def to_sepia(self, alpha: float = 1.0) -> Pipeline: ...
    def rgb_shift(
        self,
        r_shift_range: tuple[float, float] = (-20, 20),
        g_shift_range: tuple[float, float] = (-20, 20),
        b_shift_range: tuple[float, float] = (-20, 20),
    ) -> Pipeline: ...
    def random_gamma(
        self, gamma_range: tuple[float, float] = (80, 120)
    ) -> Pipeline: ...
    def random_fog(
        self, fog_coef_range: tuple[float, float] = (0.3, 1.0), alpha_coef: float = 0.08
    ) -> Pipeline: ...
    def atmospheric_fog(
        self,
        density_range: tuple[float, float] = (1.0, 3.0),
        fog_color: tuple[int, int, int] = (200, 200, 200),
        depth_mode: str = "linear",
    ) -> Pipeline: ...
    def spatter(
        self,
        mean_range: tuple[float, float] = (0.65, 0.65),
        std_range: tuple[float, float] = (0.3, 0.3),
        gauss_sigma_range: tuple[float, float] = (2.0, 3.0),
        cutout_threshold_range: tuple[float, float] = (0.68, 0.68),
        intensity_range: tuple[float, float] = (0.6, 0.6),
        mode: str = "rain",
        color: tuple[int, int, int] | None = None,
    ) -> Pipeline: ...
    def random_gravel(
        self,
        gravel_roi: tuple[float, float, float, float] = (0.1, 0.4, 0.9, 0.9),
        number_of_patches: int = 2,
    ) -> Pipeline: ...
    def random_snow(
        self,
        snow_point_range: tuple[float, float] = (0.1, 0.3),
        brightness_coeff: float = 2.5,
        method: str = "bleach",
    ) -> Pipeline: ...
    def random_rain(
        self,
        slant_range: tuple[float, float] = (-10, 10),
        drop_length: int | None = None,
        drop_width: int = 1,
        drop_color: tuple[int, int, int] = (200, 200, 200),
        blur_value: int = 7,
        brightness_coefficient: float = 0.7,
        rain_type: str = "default",
    ) -> Pipeline: ...
    def random_shadow(
        self,
        shadow_roi: tuple[float, float, float, float] = (0, 0.5, 1, 1),
        num_shadows_range: tuple[int, int] = (1, 2),
        shadow_dimension: int = 5,
        shadow_intensity_range: tuple[float, float] = (0.5, 0.5),
    ) -> Pipeline: ...
    def plasma_shadow(
        self,
        shadow_intensity_range: tuple[float, float] = (0.3, 0.7),
        plasma_size: int = 256,
        roughness: float = 3.0,
    ) -> Pipeline: ...
    def plasma_brightness_contrast(
        self,
        brightness_range: tuple[float, float] = (-0.3, 0.3),
        contrast_range: tuple[float, float] = (-0.3, 0.3),
        plasma_size: int = 256,
        roughness: float = 3.0,
    ) -> Pipeline: ...
    def illumination(
        self,
        mode: str = "linear",
        intensity_range: tuple[float, float] = (0.01, 0.2),
        effect_type: str = "both",
    ) -> Pipeline: ...
    def film_grain(
        self,
        intensity_range: tuple[float, float] = (0.1, 0.3),
        grain_size_range: tuple[int, int] = (1, 3),
        *,
        per_channel: bool = False,
    ) -> Pipeline: ...
    def iso_noise(
        self,
        color_shift_range: tuple[float, float] = (0.01, 0.05),
        intensity_range: tuple[float, float] = (0.1, 0.5),
    ) -> Pipeline: ...
    def glass_blur(
        self, sigma: float = 0.7, max_delta: int = 4, iterations: int = 2
    ) -> Pipeline: ...
    def zoom_blur(
        self,
        max_factor_range: tuple[float, float] = (1.0, 1.31),
        step_factor_range: tuple[float, float] = (0.01, 0.03),
    ) -> Pipeline: ...
    def stochastic_convolution(
        self,
        kernel_range: tuple[int, int] = (3, 7),
        strength_range: tuple[float, float] = (0.0, 1.0),
        *,
        per_channel: bool = False,
        padding_mode: str = "reflect",
    ) -> Pipeline: ...
    def advanced_blur(
        self,
        kernel_range: tuple[int, int] = (3, 7),
        sigma_x_range: tuple[float, float] = (0.2, 1.0),
        sigma_y_range: tuple[float, float] = (0.2, 1.0),
        rotate_range: tuple[float, float] = (-90.0, 90.0),
        beta_range: tuple[float, float] = (0.5, 8.0),
        noise_range: tuple[float, float] = (0.75, 1.25),
    ) -> Pipeline: ...
    def blur(self, kernel_range: tuple[int, int] = (3, 7)) -> Pipeline: ...
    def median_blur(self) -> Pipeline: ...
    def planckian_jitter(
        self, temperature_range: tuple[float, float] = (3000, 15000)
    ) -> Pipeline: ...
    def vignetting(
        self,
        intensity_range: tuple[float, float] = (0.2, 0.5),
        center_range: tuple[float, float] = (0.3, 0.7),
    ) -> Pipeline: ...
    def random_tone_curve(self, scale: float = 0.1) -> Pipeline: ...
    def clahe(
        self, clip_limit: float = 2.0, *, grid: tuple[int, int] = (8, 8)
    ) -> Pipeline: ...
    def chromatic_aberration(
        self,
        red_range: tuple[float, float] = (0.0, 0.05),
        blue_range: tuple[float, float] = (-0.05, 0.0),
        *,
        interpolation: str = "bilinear",
    ) -> Pipeline: ...
    def defocus(self, radius_range: tuple[int, int] = (1, 3)) -> Pipeline: ...
    def channel_dropout(
        self,
        channels_to_drop: Iterable[int] | None = None,
        dropout_ratio: float = 0.5,
        fill: float | str = 0,
    ) -> Pipeline: ...
    def grid_mask(
        self,
        num_grid_range: tuple[int, int] = (3, 7),
        line_width_range: tuple[float, float] = (0.2, 0.5),
        rotation_range: tuple[float, float] = (0, 0),
        *,
        fill: float = 0,
        fill_mask: int | None = None,
    ) -> Pipeline: ...
    def xy_masking(
        self,
        num_masks_x_range: tuple[int, int] = (0, 0),
        num_masks_y_range: tuple[int, int] = (0, 0),
        mask_x_length_range: tuple[int, int] | tuple[float, float] = (0, 0),
        mask_y_length_range: tuple[int, int] | tuple[float, float] = (0, 0),
        *,
        fill: float = 0,
        fill_mask: int | None = None,
    ) -> Pipeline: ...
    def pixel_dropout(
        self,
        dropout_prob: float = 0.01,
        *,
        per_channel: bool = False,
        drop_value: float | Iterable[float] | None = 0,
        mask_drop_value: int | None = None,
    ) -> Pipeline: ...
    def coarse_dropout(
        self,
        holes: tuple[int, int] = (1, 4),
        *,
        hole_height: tuple[int, int] = (4, 8),
        hole_width: tuple[int, int] = (4, 8),
        fill: float = 0.0,
    ) -> Pipeline: ...
    def motion_blur(
        self,
        length_range: tuple[int, int] = (3, 7),
        *,
        angle_range: tuple[float, float] = (0.0, 180.0),
    ) -> Pipeline: ...
    def unsharp_mask(
        self, sigma: float = 1.0, *, amount: float = 1.0, threshold: int = 0
    ) -> Pipeline: ...
    def downscale(
        self,
        scale_range: tuple[float, float] = (0.25, 0.5),
        *,
        down_interpolation: str = "nearest",
        up_interpolation: str = "nearest",
    ) -> Pipeline: ...
    def salt_and_pepper(
        self, amount: float = 0.05, *, salt_ratio: float = 0.5
    ) -> Pipeline: ...
    def grid_dropout(
        self, unit_size: int, *, ratio: float = 0.5, fill: float = 0.0
    ) -> Pipeline: ...
    def k_space_spike_noise(
        self,
        num_spikes_range: tuple[int, int] = (1, 5),
        *,
        intensity_range: tuple[float, float] = (0.1, 0.5),
        per_channel: bool = False,
    ) -> Pipeline: ...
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
    ) -> Pipeline: ...
    def gibbs_ringing(
        self, retained_fraction_range: tuple[float, float] = (0.5, 0.9)
    ) -> Pipeline: ...
    def bias_field(
        self,
        *,
        std_range: tuple[float, float] = (0.0, 0.5),
        scale_range: tuple[float, float] = (0.025, 0.025),
        per_channel: bool = False,
    ) -> Pipeline: ...
    def rician_noise(
        self,
        std_range: tuple[float, float] = (0.05, 0.15),
        *,
        per_channel: bool = False,
    ) -> Pipeline: ...
    def shot_noise(self, intensity: float = 0.2) -> Pipeline: ...
    def webp(self, quality: int | Iterable[int]) -> Pipeline: ...
    def jpeg(self, quality: int | Iterable[int]) -> Pipeline: ...
    def rgb(self) -> Pipeline: ...
    def to_dtype(self, dtype: str, scale: bool = False) -> Pipeline: ...
    def convert_image_dtype(self, dtype: str) -> Pipeline: ...
    def rotate(self, angle: int) -> Pipeline: ...
    def arbitrary_rotate(
        self,
        angle: float,
        interpolation: str = "nearest",
        expand: bool = False,
        fill: int | Iterable[int] = 0,
        center: Iterable[float] | None = None,
    ) -> Pipeline: ...
    def random_affine(
        self,
        degrees: float | Iterable[float],
        translate: Iterable[float] | None = None,
        scale: Iterable[float] | None = None,
        shear: float | Iterable[float] | None = None,
        interpolation: str = "nearest",
        fill: int | Iterable[int] = 0,
        shear_ranges: Iterable[float] | None = None,
    ) -> Pipeline: ...
    def perspective(
        self,
        start_points: Iterable[Iterable[float]],
        end_points: Iterable[Iterable[float]],
        interpolation: str = "bilinear",
        fill: int | Iterable[int] = 0,
    ) -> Pipeline: ...
    def random_perspective(
        self,
        distortion_scale: float = 0.5,
        probability: float = 0.5,
        interpolation: str = "bilinear",
        fill: int | Iterable[int] = 0,
    ) -> Pipeline: ...
    def elastic_transform(
        self,
        alpha: float,
        sigma: float,
        interpolation: str = "bilinear",
        fill: int | Iterable[int] = 0,
    ) -> Pipeline: ...
    def normalize(self, mean: list[float], std: list[float]) -> Pipeline: ...
    def hwc_to_chw(self) -> Pipeline: ...
    def chw_to_hwc(self) -> Pipeline: ...
    def skip(self, count: int) -> Pipeline: ...
    def take(self, count: int) -> Pipeline: ...
    def mixup(self, num_classes: int, alpha: float = 1.0) -> Pipeline: ...
    def cutmix(self, num_classes: int, alpha: float = 1.0) -> Pipeline: ...
    def batch(self, size: int, *, drop_last: bool = False) -> Pipeline: ...
    def seed(self, seed: int) -> Pipeline: ...
    def shuffle(self, seed: int | None = None) -> Pipeline: ...
    def epoch(self, epoch: int) -> Pipeline: ...
    def workers(self, num_workers: int) -> Pipeline: ...
    def prefetch_batches(self, prefetch: int) -> Pipeline: ...
    def dag_managed_budget_bytes(self, max_bytes: int) -> Pipeline: ...
    def with_numpy(self, enabled: bool = True) -> Pipeline: ...
    def execute(self, *, as_numpy: bool | None = None) -> DataLoader: ...
    def explain(self) -> str: ...
