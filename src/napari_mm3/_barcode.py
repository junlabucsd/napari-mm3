"""Map CropTraps peaks to trap IDs within each field of view.

Stage positions estimate trap IDs across the acquisition. Printed barcodes
calibrate those estimates and confirm them in individual fields of view.

To read a barcode: find the trench edge and which side the traps are on,
locate the barcode row beyond the trap tips, then fit each dot slot along
that row using a gaussian.
Assigning trap IDs: fit trap ID against along-row stage position
using clean reads from every field, then check each field's prediction
against its own barcodes.

Slots run from 0 to 9 from left to right. Fixed dots (limiters) occupy
slots 0 and 9. The right limiter marks the numbered trap. Slots 2–8
encode its number in multiples of 20, most significant bit first.
"""

import argparse
import json
import warnings
from dataclasses import MISSING, dataclass, field, fields, replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated, get_args

import nd2
import numpy as np
import pandas as pd
import yaml
from magicgui.types import FileDialogMode
from magicgui.widgets import ComboBox, Label, PushButton
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from napari import Viewer
from napari.layers import Image
from napari.qt.threading import create_worker
from scipy import ndimage as ndi

from ._deriving_widgets import FOVList, MM3Container2
from .utils import YXImage

# Printed barcode layout, most significant bit first.
TRAPS_PER_BARCODE = 20
BARCODE_MAX_VALUE = 2000
RIGHT_LIMITER_SLOT = 9
BIT_SLOTS = np.arange(2, RIGHT_LIMITER_SLOT)
BIT_WEIGHTS = 2 ** np.arange(len(BIT_SLOTS))[::-1]

# Device geometry
TRAP_HEIGHT_UM = 19.5
TRAP_PITCH_UM = 4.927  # Approximate pitch measured by FFT.
LIMITER_SPACING_UM = 17.615  # Measured median.
SLOT_PITCH_UM = LIMITER_SPACING_UM / RIGHT_LIMITER_SLOT
BARCODE_DOT_WIDTH_UM = 1.235
BARCODE_ROW_OFFSET_UM = -28.6
ROW_GAP_UM = 100

# FOVMeasurement detection
TRAP_SAMPLE_START_UM = 1.3
EDGE_GRADIENT_SIGMA_UM = 0.195  # Apparent edge blur in phase images.
MIN_TRENCH_CONTRAST = 0.06  # Between blank (<0.03) and trench (~0.3).

# Full-frame illumination and crop distances from the trench edge.
DISC_SAMPLE_STEP_UM = 0.52
DISC_SMOOTH_WIDTH_UM = 2.6
RIM_MARGIN_UM = 3.25  # Avoid illumination falloff at the rim.
TRAP_SIDE_CROP_UM = 34.45
CHANNEL_SIDE_CROP_UM = 9.75

# Barcode detection
# Row distance varies by about 2 µm between acquisitions.
BARCODE_OFFSET_RADIUS_UM = 2.6
PEAK_SIGMA_UM = 0.39  # Includes optical blur.
PEAK_FIT_RADIUS_UM = 0.975


class FovStatus(StrEnum):
    """Outcome of the barcode check for one masked field."""

    NO_TRENCH = "No trench edge"
    NO_BARCODE = "No usable barcode"
    CALIBRATION_FAILED = "Stage calibration failed"
    STAGE_ONLY = "No usable barcode · Trap IDs from stage XY"
    DISAGREEMENT = "No barcode matches the stage estimate"
    PARTIAL = "Only some barcodes match the stage estimate"
    CONFIRMED = "Confirmed by barcode"


@dataclass
class InPaths:
    """Original image data and the corresponding TIFF crop masks."""

    nd2_path: Annotated[
        Path,
        {
            "label": "ND2 acquisition",
            "mode": FileDialogMode.EXISTING_FILE,
            "filter": "ND2 files (*.nd2)",
            "tooltip": "ND2 file with phase images and stage positions.",
        },
    ]
    channel_masks: Annotated[
        Path,
        {
            "label": "Trap masks",
            "mode": FileDialogMode.EXISTING_FILE,
            "filter": "YAML files (*.yaml *.yml)",
            "tooltip": "CropTraps YAML. Only FOVs with at least one trap mask are included.",
        },
    ] = Path("analysis/channel_masks.yaml")


@dataclass
class OutPaths:
    """Destination for trap assignments."""

    output: Annotated[
        Path,
        {
            "label": "Trap assignments",
            "mode": FileDialogMode.OPTIONAL_FILE,
            "filter": "CSV files (*.csv)",
            "tooltip": "CSV mapping each FOV and peak ID to a trap ID.",
        },
    ] = Path("analysis/numbered_traps.csv")


@dataclass
class RunParams:
    """Acquisition settings and thresholds for reading barcodes."""

    fovs: Annotated[
        FOVList,
        {
            "label": "FOVs",
            "tooltip": "Leave blank for all masked fields of view, or enter numbers and "
            "inclusive ranges such as 1-3, 7. Trap ID calibration uses all fields of view "
            "in the acquisition.",
        },
    ] = field(default_factory=lambda: FOVList([]))
    phase_channel: Annotated[
        str,
        {
            "label": "Phase channel",
            "tooltip": "Exact phase channel name in the ND2 file.",
        },
    ] = "MS-PC"
    full_frame: Annotated[
        bool,
        {
            "label": "Circular illumination",
            "tooltip": "Crop the illuminated disc in full ND2 frames.",
        },
    ] = False
    left_crop_px: Annotated[
        int,
        {
            "label": "Left crop (px)",
            "tooltip": "Columns removed from the left during TIFF export.",
            "min": 0,
        },
    ] = 0
    pxl2um: Annotated[
        float,
        {
            "label": "Pixel size (µm/px)",
            "tooltip": "Filled from the ND2 file when an acquisition is selected.",
            "min": 0.0,
            "step": 0.000001,
        },
    ] = 0.0

    min_dot_snr: Annotated[
        float,
        {
            "label": "Minimum dot SNR",
            "tooltip": "Applies to all barcode dots, including both end dots. "
            "At 5, the fitted peak must exceed five times the estimated noise.",
            "min": 0.0,
            "step": 0.1,
        },
    ] = 5.0
    limiter_brightness_fraction: Annotated[
        float,
        {
            "label": "End dot brightness fraction",
            "tooltip": "At 0.25, peaks above 25% of the strongest interior peak "
            "are end dot candidates. The reference peak must be at least one "
            "barcode slot from either side of the image.",
            "min": 0.0,
            "max": 1.0,
            "step": 0.01,
        },
    ] = 0.25

    def validate(self) -> None:
        """Check the shared CLI and widget settings before reading frames."""
        if self.left_crop_px < 0:
            raise ValueError("Left crop must be nonnegative")
        if not 0 < self.pxl2um < np.inf:
            raise ValueError("Pixel size must be finite and positive")
        if not 0 < self.min_dot_snr < np.inf:
            raise ValueError("Minimum dot SNR must be finite and positive")
        if not 0 < self.limiter_brightness_fraction < 1:
            raise ValueError("Limiter brightness fraction must be between 0 and 1")


@dataclass
class BarcodeRead:
    """Trap number and right limiter column in ND2 frame pixels."""

    value: int
    x_px: float
    clean: bool


@dataclass
class FOVMeasurement:
    """Crop, edge, stage position and barcode measurements for one field.

    The half-open crop bounds, edge row and barcode columns all refer to
    the raw ND2 frame, even when the traps point down. The measured
    barcode offset is the selected row minus the edge row with traps up.
    The expected offset is the median over all fields and centers each
    field's local search. Trap IDs and status are filled in by
    `assign_trap_ids` for masked fields.
    """

    edge_y_px: int
    traps_below: bool
    y_lo: int
    y_hi: int
    x_lo: int
    x_hi: int
    # Read from the frame metadata once the field is measured.
    stage_xy_um: tuple[float, float] = (np.nan, np.nan)
    expected_barcode_offset_px: int | None = None
    barcode_offset_px: int | None = None
    barcodes: list[BarcodeRead] = field(default_factory=list)
    trap_ids: dict[int, int] = field(default_factory=dict)
    status: FovStatus | None = None

    def oriented_view(self, phase: YXImage) -> tuple[YXImage, int]:
        """Return the traps-up crop of the phase frame and its local edge row."""
        image = phase[self.y_lo : self.y_hi, self.x_lo : self.x_hi]
        if self.traps_below:
            return image[::-1], self.y_hi - 1 - self.edge_y_px
        return image, self.edge_y_px - self.y_lo


@dataclass
class _StageCalibration:
    """Stage-predicted trap IDs expressed in image terms.

    The center column of each frame is x = (width - 1) / 2. Trap IDs decrease
    to the right when the pitch is positive.
    """

    center_trap_id_by_fov: dict[int, float]
    pitch_px: float


# masks[fov][peak_id] = [[y_lo, y_hi], [x_lo, x_hi]] (zero-based, half-open bounds).
# FOVs start at 1. The peak ID is the mask's center column in TIFF pixels.
type _Masks = dict[int, dict[int, list[list[int]]]]


def gen_default_run_params(in_paths: InPaths) -> RunParams:
    """Return defaults with the pixel size read from the ND2 file."""
    with nd2.ND2File(in_paths.nd2_path) as movie:
        voxel = movie.voxel_size()
    if not (0 < voxel.x < np.inf and np.isclose(voxel.x, voxel.y)):
        raise ValueError(
            f"Expected square, finite ND2 pixels, got {voxel.x} × {voxel.y} µm"
        )
    return RunParams(pxl2um=voxel.x)


def _phase_channel(movie: nd2.ND2File, params: RunParams) -> int:
    """Return the index of the phase channel in the ND2 file."""
    channel_names = [channel.channel.name for channel in movie.metadata.channels]
    if params.phase_channel not in channel_names:
        raise ValueError(
            f"Phase channel {params.phase_channel!r} is missing. "
            f"Available channels are {', '.join(channel_names)}."
        )
    return channel_names.index(params.phase_channel)


def trench_edge_profiles(image: YXImage, pixel_size_um: float) -> np.ndarray:
    """Return absolute vertical gradients by column block and image row.

    Blocks span two trap pitches. Ignore partial blocks and zero the rows
    near the image boundaries where filter padding affects the gradient.
    """
    height, width = image.shape
    block_width_px = round(2 * TRAP_PITCH_UM / pixel_size_um)
    n_blocks = width // block_width_px
    sigma_px = EDGE_GRADIENT_SIGMA_UM / pixel_size_um

    # Average signed gradients first so opposing gradients from debris cancel.
    gradient_y = ndi.gaussian_filter1d(image, sigma_px, axis=0, order=1)
    complete_blocks = gradient_y[:, : n_blocks * block_width_px].reshape(
        height, n_blocks, block_width_px
    )
    profiles = np.abs(complete_blocks.mean(axis=2).T)
    border = int(np.ceil(3 * sigma_px))
    profiles[:, :border] = 0
    profiles[:, -border:] = 0
    return profiles


def _trap_contrast(strip: YXImage, trap_pitch_px: float) -> float:
    """Measure how strongly vertical trap walls stand out in a horizontal strip.

    Averaging down each column preserves the stripes made by trap walls and
    gaps. Subtract a smooth background so uneven illumination across the
    image contributes less to the standard deviation.
    """
    if not len(strip):
        return 0.0
    profile = strip.mean(axis=0)
    background = ndi.gaussian_filter1d(profile, trap_pitch_px)
    return np.std(profile - background)


def _measure_edge(image: YXImage, pixel_size_um: float) -> tuple[int, bool] | None:
    """Return (edge row, traps below), or None if the edge is too faint."""
    # A trench spans most blocks, while printed numerals span only about half.
    profiles = trench_edge_profiles(image, pixel_size_um)
    gradient = np.quantile(profiles, 0.25, axis=0)
    edge_row = int(np.argmax(gradient))

    # Express the gradient as fractional intensity change over one filter sigma.
    sigma_px = EDGE_GRADIENT_SIGMA_UM / pixel_size_um
    contrast = gradient[edge_row] * sigma_px / np.median(image)
    if not contrast > MIN_TRENCH_CONTRAST:
        return None

    # Compare matching strips on either side of the trench edge. Vertical
    # traps produce stronger variation across columns than the flow channel.
    trap_pitch_px = TRAP_PITCH_UM / pixel_size_um
    start_px = round(TRAP_SAMPLE_START_UM / pixel_size_um)
    end_px = round(TRAP_HEIGHT_UM / pixel_size_um)
    above = image[max(edge_row - end_px, 0) : max(edge_row - start_px, 0)]
    below = image[edge_row + start_px : edge_row + end_px]
    contrast_above = _trap_contrast(above, trap_pitch_px)
    contrast_below = _trap_contrast(below, trap_pitch_px)

    return edge_row, bool(contrast_below >= contrast_above)


def _illuminated_circle(
    phase: YXImage, pixel_size_um: float
) -> tuple[float, float, float]:
    """Estimate center x, center y and equal-area radius in full-frame pixels."""
    step = max(1, round(DISC_SAMPLE_STEP_UM / pixel_size_um))
    smooth_width = round(DISC_SMOOTH_WIDTH_UM / (step * pixel_size_um))
    small = ndi.uniform_filter(phase[::step, ::step], smooth_width)
    height, width = small.shape
    center = small[3 * height // 8 : 5 * height // 8, 3 * width // 8 : 5 * width // 8]
    rows, columns = np.nonzero(small > 0.5 * np.median(center))
    radius_px = np.sqrt(len(rows) / np.pi) * step
    return columns.mean() * step, rows.mean() * step, radius_px


def measure_fov(
    phase: YXImage,
    *,
    pixel_size_um: float,
    label: str,
    full_frame: bool,
) -> FOVMeasurement | None:
    """Return the crop and trench edge of a field, or None if it has no trench edge."""
    if not full_frame:
        edge = _measure_edge(phase, pixel_size_um)
        if edge is None:
            return None
        edge_row, traps_below = edge
        y_lo = x_lo = 0
        y_hi, x_hi = phase.shape
    else:
        # Locate the edge in a central square, then measure across the widest usable band.
        center_x, center_y, radius = _illuminated_circle(phase, pixel_size_um)
        usable_radius = radius - RIM_MARGIN_UM / pixel_size_um
        half_side = int(usable_radius / np.sqrt(2))
        x_lo = round(center_x) - half_side
        y_lo = round(center_y) - half_side
        square = phase[y_lo : y_lo + 2 * half_side, x_lo : x_lo + 2 * half_side]
        coarse = _measure_edge(square, pixel_size_um)
        if coarse is None:
            return None

        # Include the barcode on the trap side and stay clear of printed numerals.
        coarse_row, coarse_below = coarse
        edge_row = y_lo + coarse_row
        trap_side_px = round(TRAP_SIDE_CROP_UM / pixel_size_um)
        channel_side_px = round(CHANNEL_SIDE_CROP_UM / pixel_size_um)
        above, below = (
            (channel_side_px, trap_side_px)
            if coarse_below
            else (trap_side_px, channel_side_px)
        )
        y_lo = max(edge_row - above, int(np.ceil(center_y - usable_radius)))
        y_hi = min(edge_row + below, int(np.floor(center_y + usable_radius)))
        farthest_dy = max(abs(y_lo - center_y), abs(y_hi - 1 - center_y))
        half_chord = np.sqrt(usable_radius**2 - farthest_dy**2)
        x_lo = int(np.ceil(center_x - half_chord))
        x_hi = int(np.floor(center_x + half_chord))

        edge = _measure_edge(phase[y_lo:y_hi, x_lo:x_hi], pixel_size_um)
        if edge is None:
            raise ValueError(f"{label}: trench found in square but not in band")
        edge_row, traps_below = edge
        if traps_below != coarse_below:
            raise ValueError(f"{label}: trap side changed")

    return FOVMeasurement(
        edge_y_px=y_lo + edge_row,
        traps_below=traps_below,
        y_lo=y_lo,
        y_hi=y_hi,
        x_lo=x_lo,
        x_hi=x_hi,
    )


def _barcode_strip(
    phase: YXImage,
    measurement: FOVMeasurement,
    offsets_px: np.ndarray,
    dot_width_px: int,
) -> tuple[YXImage, int]:
    """Copy the possible barcode rows and express the trench edge relative to them.

    Offsets increase down the traps-up image. The edge can lie outside the strip.
    """
    oriented, edge_row = measurement.oriented_view(phase)
    # Allow one dot width for the local search and two more for the signal.
    margin = 3 * dot_width_px
    start = max(0, edge_row + int(offsets_px[0]) - margin)
    stop = max(0, edge_row + int(offsets_px[-1]) + margin + 1)
    return oriented[start:stop].copy(), edge_row - start


def barcode_row_variance(
    oriented: YXImage, edge_row: int, offsets_px: np.ndarray
) -> np.ndarray:
    """Return row variances at signed traps-up offsets, with NaN outside the image."""
    rows = edge_row + offsets_px
    inside = (rows >= 0) & (rows < len(oriented))
    variance = np.full(offsets_px.shape, np.nan)
    variance[inside] = np.var(oriented[rows[inside]], axis=1)
    return variance


def estimate_barcode_offset(profiles: np.ndarray, offsets_px: np.ndarray) -> int:
    """Find the offset with the highest median variance across FOVs.

    Each row is one FOV's variance profile, with NaN for offsets outside the image.
    """
    visible = np.isfinite(profiles).any(axis=0)
    if not visible.any():
        raise ValueError("Barcode search window is outside every trench image")
    median_variance = np.nanmedian(profiles[:, visible], axis=0)
    return int(offsets_px[visible][np.argmax(median_variance)])


def find_barcode_row(
    oriented: YXImage, expected_row_px: int, radius_px: int
) -> int | None:
    """Find the highest-variance row in the window, or None if it misses the image."""
    window_lo = max(expected_row_px - radius_px, 0)
    window_hi = min(expected_row_px + radius_px, len(oriented) - 1)
    if window_lo > window_hi:
        return None
    row_variance = np.var(oriented[window_lo : window_hi + 1], axis=1)
    return window_lo + int(np.argmax(row_variance))


def fit_dot_peaks(
    signal: np.ndarray, centers_px: np.ndarray, *, pixel_size_um: float
) -> np.ndarray:
    """Return signed peak heights in noise units for a median-subtracted profile.

    Fit a constant, a slope and a Gaussian peak in a window around each center.
    The profile must cover every window.
    """
    radius_px = round(PEAK_FIT_RADIUS_UM / pixel_size_um)
    offsets_px = np.arange(-radius_px, radius_px + 1)
    columns_px = centers_px[:, None] + offsets_px
    if not (np.all(columns_px >= 0) and np.all(columns_px <= len(signal) - 1)):
        raise ValueError(
            f"Peak fit needs {radius_px} pixels of signal on either side of each center"
        )
    samples = np.interp(columns_px, np.arange(len(signal)), signal)

    # A quadratic background could absorb the peak in this short window.
    peak_sigma_px = PEAK_SIGMA_UM / pixel_size_um
    peak = np.exp(-0.5 * (offsets_px / peak_sigma_px) ** 2)
    design = np.column_stack((np.ones_like(peak), offsets_px, peak))
    coefficients = np.linalg.lstsq(design, samples.T, rcond=None)[0]

    # Most columns are background. Scale their MAD for Gaussian noise.
    noise = 1.4826 * np.median(abs(signal))
    if not noise > 0:
        raise ValueError("Peak fit requires a positive noise estimate")
    return coefficients[2] / noise


def _bright_run_centers(signal: np.ndarray, brightness_fraction: float) -> np.ndarray:
    """Return subpixel midpoints of complete bright runs in the normalized profile."""
    is_bright = signal > brightness_fraction

    # Interpolate the threshold crossings, skipping runs cut by either border.
    edges = np.flatnonzero(np.diff(is_bright))
    if is_bright[0]:
        edges = edges[1:]
    if is_bright[-1]:
        edges = edges[:-1]
    crossings = edges + (brightness_fraction - signal[edges]) / (
        signal[edges + 1] - signal[edges]
    )
    return (crossings[::2] + crossings[1::2]) / 2


def _limiter_pairs(
    profile: np.ndarray,
    pixel_size_um: float,
    params: RunParams,
) -> list[tuple[float, float, bool]]:
    """Pair bright dots with a spacing error strictly less than half a slot.

    Return (left_px, right_px, inferred) triples. Both end dots must pass the
    same signal-to-noise test as the bits. If no bright pair qualifies, fit
    each remaining dot's predicted partner and mark the pair as inferred.
    """
    limiter_spacing_px = LIMITER_SPACING_UM / pixel_size_um
    slot_pitch_px = SLOT_PITCH_UM / pixel_size_um
    centers = _bright_run_centers(profile, params.limiter_brightness_fraction)

    # Even a strip of pure noise has peaks above the relative brightness cutoff.
    radius_px = round(PEAK_FIT_RADIUS_UM / pixel_size_um)
    centers = centers[
        (centers >= radius_px) & (centers <= len(profile) - 1 - radius_px)
    ]
    if not len(centers):
        return []
    scores = fit_dot_peaks(profile, centers, pixel_size_um=pixel_size_um)
    centers = centers[scores > params.min_dot_snr]

    pairs: list[tuple[float, float, bool]] = []
    for left_px in centers:
        spacing_error_px = np.abs(centers - left_px - limiter_spacing_px)
        best = np.argmin(spacing_error_px)
        if spacing_error_px[best] < slot_pitch_px / 2:
            pairs.append((left_px, centers[best], False))
    if pairs:
        return pairs

    # Treat each bright center as either limiter and test its predicted partner.
    anchors = np.repeat(centers, 2)
    partners = anchors + np.tile(
        [-limiter_spacing_px, limiter_spacing_px], len(centers)
    )
    left = np.minimum(anchors, partners)
    right = np.maximum(anchors, partners)
    inside = (left >= slot_pitch_px) & (right <= len(profile) - 1 - slot_pitch_px)
    if not inside.any():
        return pairs

    scores = fit_dot_peaks(profile, partners[inside], pixel_size_um=pixel_size_um)
    for i, score in zip(np.flatnonzero(inside), scores):
        if score > params.min_dot_snr:
            pairs.append((left[i], right[i], True))
    return pairs


def barcode_profile(
    oriented: YXImage, barcode_row: int, *, pixel_size_um: float
) -> np.ndarray:
    """Return the column signal of the barcode strip around `barcode_row`.

    The strip spans one dot width above the row to two below, clipped at the
    image border. Scale the median-subtracted column sums by the strongest
    peak at least one slot from either side. Return zeros if none is positive.
    """
    dot_width_px = round(BARCODE_DOT_WIDTH_UM / pixel_size_um)
    strip_top = max(barcode_row - dot_width_px, 0)
    strip = oriented[strip_top : barcode_row + dot_width_px * 2, :]
    column_sum = strip.sum(axis=0, dtype=float)
    barcode_signal = column_sum - np.median(column_sum)

    # Keep bright edges from setting the threshold for the whole strip.
    margin_px = int(np.ceil(SLOT_PITCH_UM / pixel_size_um))
    peak = np.max(barcode_signal[margin_px:-margin_px], initial=0)
    if peak == 0:
        return np.zeros_like(barcode_signal)
    return barcode_signal / peak


def read_row_barcodes(
    oriented: YXImage,
    barcode_row: int,
    *,
    pixel_size_um: float,
    params: RunParams,
    x_offset_px: int = 0,
) -> list[BarcodeRead]:
    """Decode usable barcodes in a traps-up row, adding the crop's left offset.

    Vertically clipped or inferred reads can check an ID after calibration.
    """
    height, width = oriented.shape
    dot_width_px = BARCODE_DOT_WIDTH_UM / pixel_size_um
    slot_pitch_px = SLOT_PITCH_UM / pixel_size_um
    near_vertical_border = (
        barcode_row - dot_width_px <= 0 or barcode_row + dot_width_px >= height - 1
    )

    profile = barcode_profile(oriented, barcode_row, pixel_size_um=pixel_size_um)
    reads = []
    for left_px, right_px, inferred in _limiter_pairs(profile, pixel_size_um, params):
        if left_px < slot_pitch_px or right_px > width - 1 - slot_pitch_px:
            continue

        bit_centers_px = left_px + BIT_SLOTS * (right_px - left_px) / RIGHT_LIMITER_SLOT
        scores = fit_dot_peaks(profile, bit_centers_px, pixel_size_um=pixel_size_um)
        number = int((scores > params.min_dot_snr) @ BIT_WEIGHTS)
        value = number * TRAPS_PER_BARCODE
        if value <= BARCODE_MAX_VALUE:
            clean = not near_vertical_border and not inferred
            reads.append(BarcodeRead(value, x_offset_px + right_px, clean))
    return reads


def _first_frame_indices(movie: nd2.ND2File) -> dict[int, int]:
    """Map one-based FOVs to the ND2 frame index at T=0."""
    return {
        axes.get(nd2.AXIS.POSITION, 0) + 1: index
        for index, axes in enumerate(movie.loop_indices)
        if axes.get(nd2.AXIS.TIME, 0) == 0
    }


def _read_phase(movie: nd2.ND2File, index: int, channel: int) -> YXImage:
    # A single-channel ND2 omits the channel axis. Copy before closing the file.
    shape = (movie.sizes[nd2.AXIS.Y], movie.sizes[nd2.AXIS.X])
    return movie.read_frame(index).reshape(-1, *shape)[channel].astype(float)


def _row_angle_rad(
    stage_x_um: np.ndarray, edge_y_um: np.ndarray, rows: np.ndarray
) -> float:
    """Fit the angle from stage +X toward +Y, with a separate intercept per row."""
    sum_xx = sum_xy = 0.0
    for row in np.unique(rows):
        mask = rows == row
        x, y = stage_x_um[mask], edge_y_um[mask]
        if np.ptp(x) == 0:
            continue
        dx, dy = x - x.mean(), y - y.mean()
        sum_xx += dx @ dx
        sum_xy += dx @ dy
    if sum_xx == 0:
        raise ValueError(
            "Stage calibration needs different stage X positions within a row"
        )
    return float(np.arctan(sum_xy / sum_xx))


def _fit_stage_map(s_um: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """Fit trap number against along-row position. Return traps/µm and intercept."""
    if not np.isfinite(s_um).all() or not np.isfinite(values).all():
        raise ValueError("Stage calibration needs finite positions and barcode values")

    # Give each distinct barcode equal weight in the initial median slope.
    ids = np.unique(values)
    positions = np.array([np.median(s_um[values == value]) for value in ids])
    i, j = np.triu_indices(len(ids), k=1)
    distance_um = positions[j] - positions[i]
    separated = distance_um != 0
    if not separated.any():
        raise ValueError(
            "Stage calibration needs different trap IDs read at different positions"
        )
    slope = np.median((ids[j] - ids[i])[separated] / distance_um[separated])
    intercept = np.median(values - slope * s_um)
    keep = np.abs(values - (slope * s_um + intercept)) <= TRAPS_PER_BARCODE / 2

    # Reconsider all reads after each fit until the two-trap cutoff stabilizes.
    design = np.column_stack([s_um, np.ones(len(s_um))])
    for _ in range(len(values)):
        if keep.sum() < 3 or np.unique(values[keep]).size < 2:
            raise ValueError(
                "Stage calibration needs at least three consistent barcode reads "
                "with at least two different trap IDs"
            )
        (slope, intercept), _, rank, _ = np.linalg.lstsq(
            design[keep], values[keep], rcond=None
        )
        if rank < 2 or not 0 < slope < np.inf:
            raise ValueError("Stage calibration requires a finite positive slope")
        inliers = np.abs(values - (slope * s_um + intercept)) <= 2
        if np.array_equal(inliers, keep):
            return slope, intercept
        keep = inliers
    raise ValueError("Stage calibration could not settle on consistent barcode reads")


def _barcode_agreement(
    barcodes: list[BarcodeRead], central_x_px: float, pitch_px: float, prediction: float
) -> FovStatus:
    """Compare the stage prediction for the central trap to each right limiter."""
    if not barcodes:
        return FovStatus.STAGE_ONLY

    # Allow one floating-point step at the largest trap ID for roundoff
    # so a half-pitch tie at either the limiter or the stage stays ambiguous.
    limit = 0.5 - np.spacing(BARCODE_MAX_VALUE)
    n_matches = 0
    for barcode in barcodes:
        offset = (barcode.x_px - central_x_px) / pitch_px
        nearest = round(offset)
        implied_id = barcode.value + nearest
        if abs(offset - nearest) < limit and abs(implied_id - prediction) < limit:
            n_matches += 1

    if not n_matches:
        return FovStatus.DISAGREEMENT
    if n_matches < len(barcodes):
        return FovStatus.PARTIAL
    return FovStatus.CONFIRMED


def _load_masks(path: Path, fovs: list[int]) -> _Masks:
    """Return the nonempty CropTraps masks of the given FOVs, or of all FOVs if empty."""
    with path.open() as stream:
        masks = yaml.safe_load(stream)
    if not masks or not any(masks.values()):
        raise ValueError(f"No trap masks found in {path}")
    masks = {fov: peaks for fov, peaks in masks.items() if peaks}
    if not fovs:
        return masks

    for fov in fovs:
        if fov not in masks:
            raise ValueError(f"FOV {fov} has no trap masks in {path.name}")
    return {fov: masks[fov] for fov in fovs}


def _calibrate_stage(
    measurements: dict[int, FOVMeasurement],
    shape: tuple[int, int],
    pixel_size_um: float,
) -> _StageCalibration:
    """Fit stage positions to clean barcode reads from the full acquisition.

    Return the predicted trap ID at each frame center and the pixels per trap.
    """
    height, width = shape
    cx, cy = (width - 1) / 2, (height - 1) / 2

    # Gaps in stage Y separate chip rows.
    stage_x_um, stage_y_um = np.array([t.stage_xy_um for t in measurements.values()]).T
    sorted_y_um = np.sort(stage_y_um)
    row_starts_um = sorted_y_um[1:][np.diff(sorted_y_um) > ROW_GAP_UM]
    rows = np.searchsorted(row_starts_um, stage_y_um, side="right")

    # Estimate the stage Y coordinate of the trench from its row in the frame.
    edge_y_px = np.array([t.edge_y_px for t in measurements.values()])
    edge_y_um = stage_y_um + pixel_size_um * (edge_y_px - cy)
    row_angle_rad = _row_angle_rad(stage_x_um, edge_y_um, rows)

    # Project stage positions onto the chip row. Image +X points toward decreasing stage X.
    along_row_um = stage_x_um * np.cos(row_angle_rad) + stage_y_um * np.sin(
        row_angle_rad
    )
    position_um_by_fov = dict(zip(measurements, along_row_um))

    positions_um, values = [], []
    for fov, measurement in measurements.items():
        for barcode in measurement.barcodes:
            if barcode.clean:
                positions_um.append(
                    position_um_by_fov[fov] - (barcode.x_px - cx) * pixel_size_um
                )
                values.append(barcode.value)
    slope, intercept = _fit_stage_map(np.array(positions_um), np.array(values))
    center_trap_id_by_fov = {
        fov: slope * position_um + intercept
        for fov, position_um in position_um_by_fov.items()
    }
    return _StageCalibration(center_trap_id_by_fov, 1 / (slope * pixel_size_um))


def fov_status(measurement: FOVMeasurement | None) -> FovStatus:
    """Return the outcome for a masked field, after `assign_trap_ids` has run."""
    if measurement is None:
        return FovStatus.NO_TRENCH
    if measurement.status is not None:
        return measurement.status
    # Only a failed stage calibration leaves a measured field unassigned.
    if measurement.barcodes:
        return FovStatus.CALIBRATION_FAILED
    return FovStatus.NO_BARCODE


def assign_trap_ids(
    measurements: dict[int, FOVMeasurement | None],
    masks: _Masks,
    nd2_path: Path,
    params: RunParams,
) -> None:
    """Estimate mask trap IDs from calibrated stage positions and check barcodes.

    Calibrate on every measured field, then set `trap_ids` and `status` on the
    masked fields that have a measurement. Raise ValueError if the stage
    calibration fails.
    """
    measured = {fov: m for fov, m in measurements.items() if m is not None}
    if not measured:
        return
    with nd2.ND2File(nd2_path) as movie:
        height, width = movie.sizes[nd2.AXIS.Y], movie.sizes[nd2.AXIS.X]
    calibration = _calibrate_stage(measured, (height, width), params.pxl2um)

    left_crop_px = params.left_crop_px
    masks = {fov: peaks for fov, peaks in masks.items() if fov in measured}
    for fov, peaks in masks.items():
        for peak_id, (_, (x_lo, x_hi)) in peaks.items():
            if not 0 <= x_lo < x_hi <= width - left_crop_px:
                raise ValueError(
                    f"FOV {fov} peak {peak_id} falls outside the ND2 frame. "
                    "Check left_crop_px and the mask bounds."
                )

    cx = (width - 1) / 2
    pitch_px = calibration.pitch_px
    for fov, peaks in masks.items():
        peak_ids = sorted(peaks)
        x_px = np.array(peak_ids) + left_crop_px
        central_x_px = x_px[np.argmin(np.abs(x_px - cx))]
        prediction = (
            calibration.center_trap_id_by_fov[fov] - (central_x_px - cx) / pitch_px
        )
        center_id = round(prediction)
        offsets = np.rint((x_px - central_x_px) / pitch_px).astype(int)
        if np.unique(offsets).size != len(peaks):
            raise ValueError(f"Duplicate trap IDs within FOV {fov}")

        measurement = measured[fov]
        measurement.trap_ids = dict(zip(peak_ids, center_id - offsets))
        measurement.status = _barcode_agreement(
            measurement.barcodes, central_x_px, pitch_px, prediction
        )


def analyze_barcodes(
    nd2_path: Path, params: RunParams
) -> dict[int, FOVMeasurement | None]:
    """Measure every T=0 frame and read its barcodes.

    Return a measurement per FOV, or None where the frame has no trench edge.
    Stage calibration uses all fields, so this covers unmasked FOVs too.
    """
    params.validate()
    pixel_size_um = params.pxl2um

    # Measure the trench edge in each frame and copy out its possible barcode rows.
    nominal_offset_px = round(BARCODE_ROW_OFFSET_UM / pixel_size_um)
    offset_radius_px = round(BARCODE_OFFSET_RADIUS_UM / pixel_size_um)
    offsets_px = nominal_offset_px + np.arange(-offset_radius_px, offset_radius_px + 1)
    dot_width_px = round(BARCODE_DOT_WIDTH_UM / pixel_size_um)
    measurements: dict[int, FOVMeasurement | None] = {}
    strips = {}
    with nd2.ND2File(nd2_path) as movie:
        if movie.sizes.get(nd2.AXIS.Z, 1) != 1:
            raise ValueError("Barcode assignment requires a single Z plane")
        channel = _phase_channel(movie, params)
        for fov, index in _first_frame_indices(movie).items():
            label = f"{nd2_path.name} FOV {fov}"
            phase = _read_phase(movie, index, channel)
            measurement = measure_fov(
                phase,
                pixel_size_um=pixel_size_um,
                label=label,
                full_frame=params.full_frame,
            )
            measurements[fov] = measurement
            if measurement is None:
                continue
            stage = movie.frame_metadata(index).channels[channel].position
            stage_xy_um = (stage.stagePositionUm.x, stage.stagePositionUm.y)
            if not np.isfinite(stage_xy_um).all():
                raise ValueError(f"Missing stage position for {label}")
            measurement.stage_xy_um = stage_xy_um
            strips[fov] = _barcode_strip(phase, measurement, offsets_px, dot_width_px)
    if not strips:
        return measurements

    # The median row over all fields centers each field's local search.
    profiles = [barcode_row_variance(*strip, offsets_px) for strip in strips.values()]
    expected_offset_px = estimate_barcode_offset(np.stack(profiles), offsets_px)
    for fov, (strip, edge_row) in strips.items():
        measurement = measurements[fov]
        measurement.expected_barcode_offset_px = expected_offset_px
        row = find_barcode_row(strip, edge_row + expected_offset_px, dot_width_px)
        if row is None:
            continue
        measurement.barcode_offset_px = row - edge_row
        measurement.barcodes = read_row_barcodes(
            strip,
            row,
            pixel_size_um=pixel_size_um,
            params=params,
            x_offset_px=measurement.x_lo,
        )
    return measurements


def locate_traps(in_paths: InPaths, params: RunParams) -> pd.DataFrame:
    """Return fov, peak_id and trap_id for each selected CropTraps mask.

    TIFFs may be cropped and vertically flipped, with no rotation.
    Supply left_crop_px to recover ND2 columns from TIFF peak IDs.

    FOVs start at 1. Peak IDs are local to each FOV. Trap IDs decrease to
    the right and are missing past trap zero. Check unconfirmed assignments
    visually.
    """
    masks = _load_masks(in_paths.channel_masks, params.fovs)
    measurements = analyze_barcodes(in_paths.nd2_path, params)
    missing = [fov for fov in masks if measurements.get(fov) is None]
    if missing:
        raise ValueError(f"No ND2 trench geometry for masked FOVs {missing}")
    assign_trap_ids(measurements, masks, in_paths.nd2_path, params)

    records = []
    flagged = []
    outside = []
    for fov in masks:
        measurement = measurements[fov]
        if measurement.status is not FovStatus.CONFIRMED:
            flagged.append(fov)

        for peak_id, trap_id in measurement.trap_ids.items():
            if trap_id < 0:
                outside.append((fov, peak_id))
                trap_id = pd.NA
            records.append((fov, peak_id, trap_id))

    if flagged:
        warnings.warn(
            f"Using stage estimates for FOVs {flagged} without unanimous barcode agreement. "
            "Inspect these FOVs visually and check the crop offset and barcode settings.",
            stacklevel=2,
        )
    if outside:
        warnings.warn(
            f"Masks past trap zero have no ID. Inspect the crop masks and left "
            f"offset for (FOV, peak_id) {outside}.",
            stacklevel=2,
        )

    result = pd.DataFrame(records, columns=["fov", "peak_id", "trap_id"])
    result["trap_id"] = result.trap_id.astype("Int64")
    return result


def write_trap_assignments(
    in_paths: InPaths, run_params: RunParams, out_paths: OutPaths
) -> None:
    """Write one CSV row per cropped trap mask for a single ND2 acquisition."""
    output = out_paths.output
    if output.exists() and (
        output.samefile(in_paths.nd2_path) or output.samefile(in_paths.channel_masks)
    ):
        raise ValueError("Output must differ from both input files")

    traps = locate_traps(in_paths, run_params)
    output.parent.mkdir(parents=True, exist_ok=True)
    traps.to_csv(output, index=False)


def plot_barcode_inspection(
    phase_frame: YXImage,
    measurement: FOVMeasurement | None,
    *,
    params: RunParams,
    fov: int,
    status: FovStatus,
) -> tuple[Image, Image]:
    """Return the phase image and an aligned RGBA overlay in display order.

    With a measurement, show its traps-up crop, the search band centered on its
    expected barcode offset, and the selected barcode row with its reads.
    Without one, show the raw frame.
    """
    # Find the measured rows and reads in the traps-up crop.
    image = phase_frame
    expected_row_px = row_px = profile = None
    reads = []
    if measurement is not None:
        image, edge_row = measurement.oriented_view(phase_frame)
        expected_row_px = edge_row + measurement.expected_barcode_offset_px
        if measurement.barcode_offset_px is not None:
            row_px = edge_row + measurement.barcode_offset_px
            profile = barcode_profile(image, row_px, pixel_size_um=params.pxl2um)
            reads = [(b.x_px - measurement.x_lo, b.value) for b in measurement.barcodes]
    search_radius_px = round(BARCODE_DOT_WIDTH_UM / params.pxl2um)
    brightness_fraction = params.limiter_brightness_fraction

    # Mid-gray text and saturated lines read on both light and dark viewers.
    text = "#8c8c8c"
    height, width = image.shape
    lo, hi = np.percentile(image, (1, 99.5))
    limits = None if lo == hi else (lo, hi)

    # Lay out the chart at twice the resolution of a 640 px viewer.
    chart_width = 1280
    left, top, bottom = 150, 132, 110
    phase_width = 1080
    phase_height = round(phase_width * height / width)
    signal_height, gap = 245, 85
    phase_bottom = bottom if profile is None else bottom + signal_height + gap
    chart_height = top + phase_height + phase_bottom
    dpi = 192
    figure = Figure(
        figsize=(chart_width / dpi, chart_height / dpi), dpi=dpi, facecolor="none"
    )
    canvas = FigureCanvasAgg(figure)

    def panel(bottom_px: int, height_px: int, ylabel: str) -> Axes:
        bounds = [
            left / chart_width,
            bottom_px / chart_height,
            phase_width / chart_width,
            height_px / chart_height,
        ]
        ax = figure.add_axes(bounds, facecolor="none")
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylabel(ylabel, color=text)
        ax.tick_params(colors=text, labelsize=9)
        ax.spines[:].set_visible(False)
        return ax

    # Phase panel: the search band, the selected row and each decoded read.
    phase = panel(phase_bottom, phase_height, "Row (px)")
    phase.set_ylim(height - 0.5, -0.5)
    figure.suptitle(f"FOV {fov}   ·   {status}", fontsize=12, color=text)

    detail = "Phase (auto contrast)" if limits is None else "Phase (P1–P99.5)"
    if expected_row_px is not None:
        phase.axhspan(
            expected_row_px - search_radius_px - 0.5,
            expected_row_px + search_radius_px + 0.5,
            color="cyan",
            alpha=0.22,
        )
        detail += f"    Search {expected_row_px} ± {search_radius_px} px"
        if expected_row_px < 0:
            detail += " (center above image)"
        elif expected_row_px >= height:
            detail += " (center below image)"
    if row_px is not None:
        phase.axhline(row_px, color="cyan", lw=1, ls="--")
        for x_px, trap_id in reads:
            phase.plot(x_px, row_px, "o", color="orange", fillstyle="none", ms=9)
            phase.annotate(
                str(trap_id),
                (x_px, row_px),
                xytext=(0, -19),
                textcoords="offset points",
                ha="center",
                color="orange",
                bbox=dict(facecolor="black", alpha=0.75, pad=1, edgecolor="none"),
            )
    phase.set_title(detail, fontsize=9, color=text)

    # Signal panel: the barcode strip profile against the end dot threshold.
    if profile is not None:
        phase.tick_params(axis="x", bottom=False, labelbottom=False)
        signal = panel(bottom, signal_height, "Signal / peak")
        signal.set_title(
            f"Barcode strip around row {row_px}", loc="left", fontsize=9, color=text
        )
        signal.plot(profile, color="#3b8fc4", lw=1)
        signal.axhline(
            brightness_fraction,
            color="#d9822b",
            ls="--",
            lw=1,
            label=f"End dot threshold {brightness_fraction:g}",
        )
        signal.legend(
            frameon=False,
            loc="lower right",
            bbox_to_anchor=(1, 1),
            borderaxespad=0,
            fontsize=9,
            labelcolor=text,
        )
    figure.axes[-1].set_xlabel("Column (px)", color=text)
    canvas.draw()

    # Return the phase and chart as napari layers. Match the top-left pixel
    # edges at (-0.5, -0.5) in phase coordinates.
    scale = np.array([height / phase_height, width / phase_width])
    translate = (0.5 - np.array([top, left])) * scale - 0.5
    phase_layer = Image(
        image,
        name=f"Phase · FOV {fov}",
        contrast_limits=limits,
        interpolation2d="linear",
    )
    chart_layer = Image(
        np.asarray(canvas.buffer_rgba()),
        name=f"Barcode inspection · FOV {fov}",
        rgb=True,
        scale=scale,
        translate=translate,
        interpolation2d="linear",
    )
    return phase_layer, chart_layer


def _inspect_fov(
    nd2_path: Path,
    params: RunParams,
    measurement: FOVMeasurement | None,
    status: FovStatus,
    fov: int,
) -> tuple[Image, Image]:
    """Show a field's measurements on its T=0 frame."""
    with nd2.ND2File(nd2_path) as movie:
        channel = _phase_channel(movie, params)
        indices = _first_frame_indices(movie)
        if fov not in indices:
            raise ValueError(f"Masked FOV {fov} is missing from {nd2_path.name}")
        phase = _read_phase(movie, indices[fov], channel)

    return plot_barcode_inspection(
        phase,
        measurement,
        params=params,
        fov=fov,
        status=status,
    )


def _find_nd2_file() -> Path:
    """Use the last TIFF export source, or a unique local ND2 without an export."""
    history = Path("history.json")
    if history.is_file():
        for entry in reversed(json.loads(history.read_text())):
            if entry[0] == "TIFFExport":
                # A missing source must not be replaced by another acquisition.
                return Path(entry[2]["nd2_file"])

    files = [path for path in Path().glob("*.nd2") if path.is_file()]
    return files[0] if len(files) == 1 else Path()


class BarcodeReader(MM3Container2):
    """Map CropTraps peaks to trap IDs within each field of view."""

    def __init__(self, viewer: Viewer) -> None:
        super().__init__(viewer, show_activity=False)
        self.viewer = viewer
        self.in_paths = InPaths(nd2_path=_find_nd2_file())
        self._params_nd2_path: Path | None = None
        self.regen_run_params()
        self.out_paths = OutPaths()
        self.native.layout().setSpacing(3)
        self.diagnostic: tuple[Image, Image] | None = None
        self.initialized = True
        self.regen_widgets()
        self.native_parent_changed.connect(self.update_view)

    def regen_run_params(self) -> None:
        path = self.in_paths.nd2_path
        if path != self._params_nd2_path:
            self.run_params = (
                gen_default_run_params(self.in_paths) if path.is_file() else RunParams()
            )

    def regen_widgets(self) -> None:
        super().regen_widgets()
        self._params_nd2_path = self.in_paths.nd2_path
        self.update_view()

    def add_dependent_widgets(self) -> None:
        super().add_dependent_widgets()
        self["fovs"].line_edit.native.setPlaceholderText("All masked FOVs")
        self.preview_widget = PushButton(text="generate preview")
        self.preview_widget.clicked.connect(self.generate_preview)
        self.preview_summary = Label(
            label="Preview",
            tooltip="Stage positions estimate trap IDs. An FOV is confirmed when "
            "at least one usable barcode is read and all usable reads agree with the estimate.",
        )
        self.preview_summary.native.setWordWrap(True)
        self.preview_fov = ComboBox(label="Inspect FOV")
        self.preview_fov.native.activated.connect(self.show_diagnostic)
        self.extend([self.preview_widget, self.preview_summary, self.preview_fov])

    def _check_input_files(self) -> bool:
        if not self.in_paths.nd2_path.is_file():
            self.preview_summary.value = "Select an ND2 acquisition file."
        elif not self.in_paths.channel_masks.is_file():
            self.preview_summary.value = "Select the trap masks YAML from CropTraps."
        else:
            return True
        return False

    def update_view(self) -> None:
        """Discard results when the inputs, settings or loaded history change."""
        self.measurements = None
        self.statuses = None
        self.preview_summary.value = ""
        self.preview_fov.hide()
        self.preview_widget.enabled = self.run_button.enabled = (
            self._check_input_files()
        )

        if self.diagnostic is None:
            return
        self._remove_diagnostic_layers()
        self.diagnostic = None
        viewer = self.viewer
        for layer in self._visible_layers:
            if layer in viewer.layers:
                layer.visible = True
        viewer.layers.selection = self._selection.intersection(viewer.layers)
        self._visible_layers.clear()
        self._selection.clear()
        viewer.dims.ndisplay = self._ndisplay
        viewer.grid.enabled = self._grid
        viewer.camera.update(self._camera)

    def generate_preview(self) -> None:
        """Check the selected masked FOVs without writing the CSV."""
        self.update_view()
        if not self.preview_widget.enabled:
            return
        self.preview_summary.value = "Reading barcodes…"
        self.enabled = False

        def analyze():
            # A failed calibration still leaves the measurements for inspection.
            masks = _load_masks(self.in_paths.channel_masks, self.run_params.fovs)
            measurements = analyze_barcodes(self.in_paths.nd2_path, self.run_params)
            try:
                assign_trap_ids(
                    measurements, masks, self.in_paths.nd2_path, self.run_params
                )
            except ValueError as error:
                return masks, measurements, error
            return masks, measurements, None

        create_worker(
            analyze,
            _connect={
                "returned": self._show_preview,
                "errored": self._preview_failed,
                "finished": lambda: setattr(self, "enabled", True),
            },
        )

    def _preview_failed(self, error: Exception) -> None:
        self.preview_summary.value = f"Preview failed. {error}"

    def _show_preview(
        self,
        result: tuple[_Masks, dict[int, FOVMeasurement | None], ValueError | None],
    ) -> None:
        # The reader may have been removed while the worker ran.
        if self.native.parent() is None:
            return
        masks, self.measurements, calibration_error = result
        self.statuses = {fov: fov_status(self.measurements.get(fov)) for fov in masks}

        n_confirmed = list(self.statuses.values()).count(FovStatus.CONFIRMED)
        summary = f"Barcodes confirm {n_confirmed} / {len(masks)} FOVs"
        if calibration_error is not None:
            summary += f"\n{calibration_error}"
        self.preview_summary.value = summary

        # Clear the old order before napari refreshes choices on layer changes.
        self.preview_fov.choices = ()
        self.preview_fov.choices = lambda _: [
            (f"{fov} · {status}", fov) for fov, status in self.statuses.items()
        ]
        self.preview_fov.show()
        self.show_diagnostic()

    def show_diagnostic(self) -> None:
        """Show the selected FOV and its barcode overlay on the napari canvas."""
        viewer = self.viewer
        fov = self.preview_fov.value
        phase, overlay = _inspect_fov(
            self.in_paths.nd2_path,
            self.run_params,
            self.measurements.get(fov),
            self.statuses[fov],
            fov,
        )
        if self.diagnostic is None:
            self._visible_layers = [layer for layer in viewer.layers if layer.visible]
            self._selection = set(viewer.layers.selection)
            self._camera = viewer.camera.dict()
            self._grid = viewer.grid.enabled
            self._ndisplay = viewer.dims.ndisplay
            for layer in self._visible_layers:
                layer.visible = False
        else:
            self._remove_diagnostic_layers()

        viewer.grid.enabled = False
        viewer.dims.ndisplay = 2
        self.diagnostic = (phase, overlay)
        viewer.add_layer(phase)
        viewer.add_layer(overlay)
        viewer.layers.selection.active = phase

        viewer.reset_view()
        if len(viewer.layers) > len(self.diagnostic):
            # reset_view includes hidden layers. Zoom to the chart within that scene.
            scene = viewer.layers.extent
            scene_size = np.ptp(scene.world, axis=0) + scene.step
            chart = overlay.extent
            chart_size = np.ptp(chart.world, axis=0) + chart.step
            viewer.camera.center = tuple(chart.world.mean(axis=0))
            displayed = list(viewer.dims.displayed)
            viewer.camera.zoom *= min(scene_size[displayed] / chart_size)

    def _remove_diagnostic_layers(self) -> None:
        for layer in self.diagnostic:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)

    def run(self) -> None:
        if self._check_input_files():
            write_trap_assignments(self.in_paths, self.run_params, self.out_paths)


def _parse_cli_args(
    argv: list[str] | None = None,
) -> tuple[InPaths, RunParams, OutPaths]:
    """Parse barcode reader arguments, defaulting to the acquisition pixel size."""
    parser = argparse.ArgumentParser(
        description="Map CropTraps peaks to trap IDs within each field of view.",
        epilog="The pixel size defaults to the acquisition calibration. "
        "Inspect unconfirmed trap IDs before use.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    for group in (InPaths, OutPaths, RunParams):
        for argument in fields(group):
            value_type, options = get_args(argument.type)
            flag = "--" + argument.name.replace("_", "-")
            help_text = options["tooltip"].replace("%", "%%")
            if value_type is bool:
                parser.add_argument(flag, action="store_true", help=help_text)
            else:
                required = argument.default is MISSING
                parser.add_argument(
                    flag,
                    type=value_type,
                    required=required,
                    default=(
                        argparse.SUPPRESS
                        if required or group is RunParams
                        else argument.default
                    ),
                    help=help_text,
                )

    args = vars(parser.parse_args(argv))
    in_paths = InPaths(args.pop("nd2_path"), args.pop("channel_masks"))
    out_paths = OutPaths(args.pop("output"))
    defaults = gen_default_run_params(in_paths)
    return in_paths, replace(defaults, **args), out_paths


if __name__ == "__main__":
    write_trap_assignments(*_parse_cli_args())
