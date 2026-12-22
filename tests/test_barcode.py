"""Regression tests for barcode reading and trap numbering on synthetic frames."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import nd2
import numpy as np
import pytest
import yaml
from napari_mm3 import _barcode

PIXEL_SIZE_UM = 0.1
SHAPE = (410, 400)
EDGE_ROW_PX = 360
LEFT_LIMITER_X_PX = 100
TRAPS_PER_UM = 0.2  # A trap pitch of 50 px.
SPACING_PX = _barcode.LIMITER_SPACING_UM / PIXEL_SIZE_UM


def _synthetic_frames(
    numbers: list[int | None],
    local_offsets_px: list[int],
    *,
    flip_odd: bool,
    decoy_in_last: bool = False,
) -> list[np.ndarray]:
    """Return trench frames whose barcode row sits at the given offset from the edge.

    Each frame has dots for its number, or none for None. The last frame can
    hold a brighter decoy row near the nominal offset.
    """
    rows_px, columns_px = np.indices(SHAPE)
    rng = np.random.default_rng(1)
    images = []
    for fov, (number, local_offset_px) in enumerate(zip(numbers, local_offsets_px)):
        slots = [] if number is None else [0, _barcode.RIGHT_LIMITER_SLOT]
        if number is not None:
            slots += [
                slot
                for slot, weight in zip(_barcode.BIT_SLOTS, _barcode.BIT_WEIGHTS)
                if number & weight
            ]
        dots = sum(
            np.exp(
                -0.5
                * ((columns_px - (LEFT_LIMITER_X_PX + slot * SPACING_PX / 9)) / 3.9)
                ** 2
            )
            for slot in slots
        )
        phase = rng.normal(1000, 0.8, SHAPE)
        phase[EDGE_ROW_PX] += 200
        phase[EDGE_ROW_PX + 1 :] += 400
        phase[150:335] += 8 * np.cos(columns_px[150:335] * 2 * np.pi / 49)
        barcode_row_px = EDGE_ROW_PX + local_offset_px
        phase += 100 * dots * np.exp(-0.5 * ((rows_px - barcode_row_px) / 3) ** 2)
        if decoy_in_last and fov == len(numbers) - 1:
            decoy_row_px = (
                EDGE_ROW_PX + round(_barcode.BARCODE_ROW_OFFSET_UM / PIXEL_SIZE_UM) + 17
            )
            phase += 300 * dots * np.exp(-0.5 * ((rows_px - decoy_row_px) / 3) ** 2)
        if flip_odd and fov % 2:
            phase = phase[::-1]
        images.append(phase)
    return images


@contextmanager
def _mock_acquisition(images: list[np.ndarray], stage_x_um: list[float]):
    """Patch nd2.ND2File to serve the images as T=0 frames of one position each."""
    channels = [
        SimpleNamespace(
            channel=SimpleNamespace(name="MS-PC"),
            position=SimpleNamespace(stagePositionUm=SimpleNamespace(x=x, y=0.0)),
        )
        for x in stage_x_um
    ]
    with patch.object(_barcode.nd2, "ND2File") as nd2_file:
        movie = nd2_file.return_value.__enter__.return_value
        movie.metadata.channels = channels[:1]
        movie.voxel_size.return_value = SimpleNamespace(
            x=PIXEL_SIZE_UM, y=PIXEL_SIZE_UM
        )
        movie.loop_indices = [{nd2.AXIS.POSITION: i} for i in range(len(images))]
        # A later time point that must be ignored.
        movie.loop_indices.append({nd2.AXIS.POSITION: 0, nd2.AXIS.TIME: 1})
        movie.sizes = {nd2.AXIS.Y: SHAPE[0], nd2.AXIS.X: SHAPE[1]}
        movie.read_frame.side_effect = images.__getitem__
        movie.frame_metadata.side_effect = lambda index: SimpleNamespace(
            channels=[channels[index]]
        )
        yield movie


def _stage_x_um(number: int) -> float:
    """Stage X that puts the right limiter of a field on trap ID 20 * number."""
    limiter_x_px = LEFT_LIMITER_X_PX + SPACING_PX
    right_of_center_um = (limiter_x_px - (SHAPE[1] - 1) / 2) * PIXEL_SIZE_UM
    return 20 * number / TRAPS_PER_UM + right_of_center_um


def test_acquisition_recenters_narrow_barcode_search(tmp_path: Path) -> None:
    nominal_offset_px = round(_barcode.BARCODE_ROW_OFFSET_UM / PIXEL_SIZE_UM)
    radius_px = round(_barcode.BARCODE_DOT_WIDTH_UM / PIXEL_SIZE_UM)
    # The local search alone cannot reach the barcode from the nominal offset.
    barcode_offset_px = -309
    assert abs(barcode_offset_px - nominal_offset_px) > radius_px

    numbers = [1, 2, 3, 4]
    local_offsets_px = [barcode_offset_px] * 3 + [barcode_offset_px + 5]
    images = _synthetic_frames(
        numbers, local_offsets_px, flip_odd=True, decoy_in_last=True
    )
    params = _barcode.RunParams(pxl2um=PIXEL_SIZE_UM)
    with _mock_acquisition(images, [_stage_x_um(n) for n in numbers]) as movie:
        measurements = _barcode.analyze_barcodes(tmp_path / "synthetic.nd2", params)

    assert movie.read_frame.call_args_list == [call(0), call(1), call(2), call(3)]
    assert list(measurements) == [1, 2, 3, 4]
    for fov, measurement in measurements.items():
        assert measurement.expected_barcode_offset_px == barcode_offset_px
        assert measurement.barcode_offset_px == local_offsets_px[fov - 1]
        (read,) = measurement.barcodes
        assert read.clean
        assert read.value == 20 * numbers[fov - 1]


def test_cli_keeps_mask_gaps_and_fills_missing_barcode(tmp_path: Path) -> None:
    nd2_path = tmp_path / "synthetic.nd2"
    masks_path = tmp_path / "synthetic_masks.yaml"
    output = tmp_path / "traps.csv"
    # Central peaks sit on traps two pitches left of each right limiter. The fourth
    # field has no barcode and a second mask two pitches right, leaving a gap.
    masks = {fov: {166: [[40, 80], [161, 171]]} for fov in range(1, 5)}
    masks[4][266] = [[40, 80], [261, 271]]
    masks_path.write_text(yaml.safe_dump(masks))

    numbers = [1, 2, 3, None]
    images = _synthetic_frames(numbers, [-309] * 4, flip_odd=False)
    stage_x_um = [_stage_x_um(n or 4) for n in numbers]
    with _mock_acquisition(images, stage_x_um):
        in_paths, run_params, out_paths = _barcode._parse_cli_args(
            [
                f"--nd2-path={nd2_path}",
                f"--channel-masks={masks_path}",
                f"--output={output}",
                "--left-crop-px=10",
                "--fovs=1-4",
                "--min-dot-snr=6.5",
            ]
        )
        with pytest.warns(UserWarning, match=r"\b4\b"):
            _barcode.write_trap_assignments(in_paths, run_params, out_paths)

    assert output.read_text().splitlines() == [
        "fov,peak_id,trap_id",
        "1,166,22",
        "2,166,42",
        "3,166,62",
        "4,166,82",
        "4,266,80",
    ]
